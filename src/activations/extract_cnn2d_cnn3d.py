"""Extract time-resolved activations from trained CNN-2D and CNN-3D FER checkpoints.

Pipeline
--------
For each stimulus video, this script:
  1. Decodes frames with ``ffmpeg`` and resizes to ``img_size x img_size``.
  2. Crops a fixed-length clip of ``clip_len`` frames (centre crop, with
     last-frame padding if the video is shorter than ``clip_len``).
  3. Normalises with ImageNet statistics and runs a forward pass through
     both the 2D (ResNet18 + temporal-pool) and 3D (Small3DCNN) checkpoints.
  4. Captures per-layer activations via ``forward_hooks`` on every leaf
     ``nn.Module`` and saves them per stimulus as a single pickle file:
     ``out_dir/<cnn2d|cnn3d>/<stem>.pkl``  →  ``dict[layer_name → ndarray]``.

The pickle layout matches all other extractors in this release
(``extract_dinov2.py``, ``qwen_vl_model.py``, ``extract_resnet18_vggface.py``)
so that ``src/rdms/compute_model_rdms.py`` can consume them uniformly.

Output layout
-------------
::

    out_dir/
      cnn2d/<stem>.pkl     # dict {layer_name: ndarray}
      cnn3d/<stem>.pkl     # dict {layer_name: ndarray}
      summary.json         # run-level metadata (paths, n_videos, ...)

Usage
-----
::

    python -m src.activations.extract_cnn2d_cnn3d \\
        --input          data/videos \\
        --checkpoint_2d  models/checkpoints/cnn2d_caer.pt \\
        --checkpoint_3d  models/checkpoints/cnn3d_caer.pt \\
        --out_dir        results/activations

To extract activations from random-init controls (no checkpoint required):

    python -m src.activations.extract_cnn2d_cnn3d \\
        --input data/videos --out_dir results/activations \\
        --untrained --seed 42
"""

import argparse
import json
import os
import pickle
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

from src.training.model_architectures import ResNet2DTemporal, Small3DCNN

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


# ---------------------------------------------------------------------------
# Model construction
# ---------------------------------------------------------------------------

def build_model(model_name: str, temporal: str = "mean") -> torch.nn.Module:
    """Return an un-loaded model architecture.

    Parameters
    ----------
    model_name : ``"cnn2d"`` or ``"cnn3d"``.
    temporal   : Temporal pooling for the 2D model only (``"mean"`` or ``"gru"``).
                 Ignored for the 3D model.
    """
    if model_name == "cnn3d":
        return Small3DCNN(num_classes=3)
    return ResNet2DTemporal(num_classes=3, temporal=temporal)


def load_model(
    checkpoint_path: str | None,
    model_name: str,
    device: torch.device,
    temporal: str = "mean",
    untrained: bool = False,
) -> torch.nn.Module:
    """Build a model and (optionally) load weights from a checkpoint.

    The checkpoint format is auto-detected: bare ``state_dict``, or a dict
    with key ``"model"`` or ``"state_dict"``.  When ``untrained=True`` the
    model is returned with the random init produced by the constructor —
    useful for the random-control baseline.
    """
    model = build_model(model_name=model_name, temporal=temporal).to(device)
    if untrained:
        model.eval()
        return model
    if not checkpoint_path:
        raise ValueError(f"Checkpoint path required for {model_name} unless --untrained is set.")

    checkpoint = torch.load(checkpoint_path, map_location=device)
    if isinstance(checkpoint, dict) and "model" in checkpoint:
        state_dict = checkpoint["model"]
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Video discovery and decoding
# ---------------------------------------------------------------------------

def iter_videos(path: str, recursive: bool) -> List[str]:
    """Return a sorted list of video file paths under ``path``.

    Accepts either a single file or a directory.  When ``recursive=True``
    the directory is walked recursively, otherwise only its immediate
    children are returned.  Files whose extension is not in
    ``VIDEO_EXTENSIONS`` are skipped.
    """
    p = Path(path)
    if p.is_file():
        if p.suffix.lower() in VIDEO_EXTENSIONS:
            return [str(p)]
        raise ValueError(f"Unsupported file extension: {p.suffix}")
    if not p.is_dir():
        raise FileNotFoundError(path)

    files: List[Path]
    if recursive:
        files = sorted([x for x in p.rglob("*") if x.is_file() and x.suffix.lower() in VIDEO_EXTENSIONS])
    else:
        files = sorted([x for x in p.iterdir() if x.is_file() and x.suffix.lower() in VIDEO_EXTENSIONS])
    return [str(x) for x in files]


def load_video_ffmpeg(path: str, img_size: int) -> np.ndarray:
    """Decode all frames of ``path`` to a ``(n_frames, H, W, 3) uint8`` array.

    Uses ``ffmpeg`` to scale every frame to ``img_size x img_size`` and emit
    raw RGB24 bytes on stdout.  This avoids depending on OpenCV and gives
    deterministic decoding across containers.
    """
    cmd = [
        "ffmpeg", "-v", "error", "-i", path,
        "-vf", f"scale={img_size}:{img_size}",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="ignore")
        raise ValueError(f"ffmpeg failed for {path}: {err[:300]}")
    frame_size = img_size * img_size * 3
    raw = proc.stdout
    if len(raw) < frame_size:
        raise ValueError(f"No frames decoded for {path}")
    n_frames = len(raw) // frame_size
    arr = np.frombuffer(raw[: n_frames * frame_size], dtype=np.uint8)
    return arr.reshape(n_frames, img_size, img_size, 3)


def sample_fixed_clip(frames: np.ndarray, clip_len: int, temporal_stride: int) -> Tuple[np.ndarray, np.ndarray]:
    """Centre-crop or pad a video down to exactly ``clip_len`` frames.

    Behaviour
    ---------
    1. Sub-sample with ``temporal_stride`` (1 = keep every frame).
    2. If the resulting clip equals ``clip_len`` → return it unchanged.
    3. If longer  → take a centred contiguous slice of length ``clip_len``.
    4. If shorter → repeat the last frame until the clip has ``clip_len`` frames.

    Returns
    -------
    clip : ``(clip_len, H, W, 3)`` uint8 array.
    idx  : ``(clip_len,)`` int32 array — index into the input ``frames``
           that each output frame came from (the repeated tail-frame index
           is repeated as well, useful for diagnostics).
    """
    frames = frames[:: max(1, temporal_stride)]
    total = frames.shape[0]
    if total <= 0:
        raise ValueError("Video has zero frames after temporal stride")

    if total == clip_len:
        idx = np.arange(total, dtype=np.int32)
        return frames, idx
    if total > clip_len:
        start = max(0, (total - clip_len) // 2)
        idx = np.arange(start, start + clip_len, dtype=np.int32)
        return frames[idx], idx

    # Right-pad with the last frame
    pad_count = clip_len - total
    pad = np.repeat(frames[-1][None, ...], pad_count, axis=0)
    out = np.concatenate([frames, pad], axis=0)
    idx = np.concatenate([np.arange(total, dtype=np.int32), np.full((pad_count,), total - 1, dtype=np.int32)])
    return out, idx


def normalize_frames(frames: np.ndarray) -> torch.Tensor:
    """Convert ``(T, H, W, 3) uint8`` → ``(T, 3, H, W) float`` with ImageNet stats.

    Output is ready to be batched with ``unsqueeze(0)`` for the 2D model
    (shape ``(1, T, C, H, W)``) or permuted for the 3D model
    (shape ``(1, C, T, H, W)``).
    """
    x = torch.from_numpy(frames.copy()).permute(0, 3, 1, 2).contiguous().float() / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return (x - mean) / std


# ---------------------------------------------------------------------------
# Hook-based activation capture
# ---------------------------------------------------------------------------

@torch.no_grad()
def _leaf_modules(model: nn.Module) -> List[Tuple[str, nn.Module]]:
    """Return ``(qualified_name, module)`` for every leaf ``nn.Module``.

    A *leaf* module is one with no children — i.e. an actual op
    (``Conv2d``, ``Linear``, ``ReLU``, ...) rather than a container.
    Hooking only leaves avoids double-recording activations that flow
    through nested ``nn.Sequential`` blocks.
    """
    out: List[Tuple[str, nn.Module]] = []
    for name, module in model.named_modules():
        if name == "":
            continue
        if len(list(module.children())) == 0:
            out.append((name, module))
    return out


@torch.no_grad()
def extract_layer_activations(
    model: nn.Module,
    model_name: str,
    frames_tchw: torch.Tensor,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    """Run one forward pass and return ``{layer_name: ndarray}``.

    A forward hook is registered on every leaf module; each hook stores
    the layer's output (cast to ``float32`` and moved to CPU) under the
    layer's qualified name with ``.`` replaced by ``__`` for safe use as
    pickle dict keys.

    Parameters
    ----------
    model_name : ``"cnn2d"`` (input is reshaped to ``(B, T, C, H, W)``) or
                 ``"cnn3d"`` (input is reshaped to ``(B, C, T, H, W)``).
    frames_tchw : ``(T, C, H, W)`` normalised tensor for one clip.
    """
    activations: Dict[str, np.ndarray] = {}
    hooks = []

    def _make_hook(layer_name: str):
        def _hook(_module: nn.Module, _inputs, output):
            # Some modules return tuples (e.g. RNNs); take the primary tensor only.
            out = output[0] if isinstance(output, (tuple, list)) else output
            if not isinstance(out, torch.Tensor):
                return
            key = layer_name.replace(".", "__")
            activations[key] = out.detach().to(torch.float32).cpu().numpy()
        return _hook

    for name, module in _leaf_modules(model):
        hooks.append(module.register_forward_hook(_make_hook(name)))

    if model_name == "cnn3d":
        # 3D conv expects channels-first time: (B, C, T, H, W)
        x = frames_tchw.unsqueeze(0).permute(0, 2, 1, 3, 4).contiguous().to(device)
    else:
        # 2D-temporal expects (B, T, C, H, W)
        x = frames_tchw.unsqueeze(0).to(device)

    _ = model(x)

    for h in hooks:
        h.remove()

    return activations


# ---------------------------------------------------------------------------
# Per-model driver
# ---------------------------------------------------------------------------

def run_one_model(
    model: torch.nn.Module,
    model_name: str,
    videos: List[str],
    out_dir: str,
    device: torch.device,
    clip_len: int,
    img_size: int,
    temporal_stride: int,
) -> Dict[str, object]:
    """Decode → clip → forward → save, for every video; return a summary dict.

    Each video produces one ``<stem>.pkl`` containing the layer-activation
    dict.  All videos are processed with the same model.
    """
    os.makedirs(out_dir, exist_ok=True)
    entries: List[Dict[str, object]] = []

    for video_path in videos:
        frames = load_video_ffmpeg(video_path, img_size=img_size)
        clip, _clip_indices = sample_fixed_clip(frames, clip_len=clip_len, temporal_stride=temporal_stride)
        x = normalize_frames(clip)
        out = extract_layer_activations(model=model, model_name=model_name, frames_tchw=x, device=device)

        stem = Path(video_path).stem
        save_path = os.path.join(out_dir, f"{stem}.pkl")
        with open(save_path, "wb") as f:
            pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)

        entries.append(
            {
                "video_path": video_path,
                "output_pkl": save_path,
                "n_layers": len(out),
            }
        )
        print(f"[{model_name}] {video_path} -> saved {len(out)} layer activations")

    return {
        "model_name": model_name,
        "n_videos": len(entries),
        "files": entries,
    }


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

def main() -> None:
    """Parse CLI args and run extraction for both 2D and 3D models."""
    parser = argparse.ArgumentParser(
        description="Extract time-resolved activations from trained FER 2D/3D checkpoints on stimulus videos."
    )
    parser.add_argument("--input", required=True, help="Stimulus video file or directory")
    parser.add_argument("--checkpoint_2d", default=None, help="Path to best 2D checkpoint (.pt)")
    parser.add_argument("--checkpoint_3d", default=None, help="Path to best 3D checkpoint (.pt)")
    parser.add_argument("--untrained", action="store_true", help="Use randomly initialized models")
    parser.add_argument("--out_dir", required=True, help="Output directory")
    parser.add_argument("--temporal_2d", default="mean", choices=["mean", "gru"])
    parser.add_argument("--clip_len", type=int, default=16)
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--temporal_stride", type=int, default=1)
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.untrained:
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        np.random.seed(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    videos = iter_videos(args.input, recursive=args.recursive)
    if args.limit is not None:
        videos = videos[: max(0, args.limit)]
    if len(videos) == 0:
        raise ValueError("No videos found to process.")

    out_dir = os.path.abspath(args.out_dir)
    out_2d = os.path.join(out_dir, "cnn2d")
    out_3d = os.path.join(out_dir, "cnn3d")
    os.makedirs(out_2d, exist_ok=True)
    os.makedirs(out_3d, exist_ok=True)

    if not args.untrained and (not args.checkpoint_2d or not args.checkpoint_3d):
        raise ValueError("Provide --checkpoint_2d and --checkpoint_3d unless --untrained is used.")

    model_2d = load_model(args.checkpoint_2d, model_name="cnn2d", device=device,
                          temporal=args.temporal_2d, untrained=args.untrained)
    model_3d = load_model(args.checkpoint_3d, model_name="cnn3d", device=device,
                          temporal="mean", untrained=args.untrained)

    summary_2d = run_one_model(model=model_2d, model_name="cnn2d", videos=videos, out_dir=out_2d,
                               device=device, clip_len=args.clip_len, img_size=args.img_size,
                               temporal_stride=args.temporal_stride)
    summary_3d = run_one_model(model=model_3d, model_name="cnn3d", videos=videos, out_dir=out_3d,
                               device=device, clip_len=args.clip_len, img_size=args.img_size,
                               temporal_stride=args.temporal_stride)

    summary = {
        "input": os.path.abspath(args.input),
        "n_videos": len(videos),
        "device": str(device),
        "untrained": args.untrained,
        "clip_len": args.clip_len,
        "img_size": args.img_size,
        "temporal_stride": args.temporal_stride,
        "cnn2d": summary_2d,
        "cnn3d": summary_3d,
    }
    summary_path = os.path.join(out_dir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
