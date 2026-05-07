"""Extract per-layer activations from the trained DINOv2-temporal model.

For each stimulus video, passes all frames through the DINOv2-temporal
transformer and records per-layer activations using forward hooks.
Saves one ``.pkl`` (dict of {layer_name: ndarray}) per stimulus to
``results/activations/dinov2_temporal/``. Output format matches
``extract_cnn2d_cnn3d.py``.

Usage::

    python -m src.activations.extract_dinov2 \\
        --input      data/videos/stimuli \\
        --checkpoint models/checkpoints/dinov2_temporal.pt \\
        --out_dir    results/activations/dinov2_temporal
"""
from __future__ import annotations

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

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
torch.set_num_threads(1)

NUM_FRAMES = 16
IMG_SIZE   = 224
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


# ---------------------------------------------------------------------------
# Model definition (must match src/training/train_dinov2_temporal.py)
# ---------------------------------------------------------------------------

class _LearnedTemporalPosEnc(nn.Module):
    """Learned positional embedding shared with the training script."""

    def __init__(self, max_len: int, dim: int) -> None:
        super().__init__()
        self.pos_embed = nn.Parameter(torch.randn(1, max_len, dim) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pos_embed[:, : x.size(1), :]


class DinoV2TemporalTransformer(nn.Module):
    """Inference-only twin of the training-time DINOv2-temporal model.

    Forward returns ``(video_logits, frame_logits)``; intermediate activations
    are recorded by :func:`extract_layer_activations` via forward hooks on
    every leaf module.
    """

    def __init__(
        self,
        num_classes: int = 3,
        num_frames: int = 16,
        dino_model_name: str = "dinov2_vitb14",
        proj_dim: int = 256,
        num_layers: int = 2,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.dino = torch.hub.load("facebookresearch/dinov2", dino_model_name)
        with torch.no_grad():
            dino_dim = self.dino(torch.randn(1, 3, 224, 224)).shape[-1]

        self.num_frames   = num_frames
        self.frame_proj   = nn.Linear(dino_dim, proj_dim)
        self.pos_enc      = _LearnedTemporalPosEnc(num_frames + 1, proj_dim)
        self.cls_token    = nn.Parameter(torch.randn(1, 1, proj_dim) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=proj_dim, nhead=num_heads,
            dim_feedforward=int(proj_dim * mlp_ratio),
            dropout=dropout, activation="gelu",
            batch_first=True, norm_first=True,
        )
        self.temporal_transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm             = nn.LayerNorm(proj_dim)
        self.frame_classifier = nn.Linear(proj_dim, num_classes)
        self.video_classifier = nn.Linear(proj_dim, num_classes)

    def forward(self, video: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, C, H, W = video.shape
        feats        = self.dino(video.view(B * T, C, H, W)).view(B, T, -1)
        proj         = self.frame_proj(feats)
        cls          = self.cls_token.expand(B, 1, -1)
        x            = self.pos_enc(torch.cat([cls, proj], dim=1))
        x            = self.norm(self.temporal_transformer(x))
        video_logits = self.video_classifier(x[:, 0, :])
        frame_logits = self.frame_classifier(x[:, 1:, :])
        return video_logits, frame_logits


# ---------------------------------------------------------------------------
# Video I/O (identical to extract_cnn2d_cnn3d.py)
# ---------------------------------------------------------------------------

def iter_videos(path: str, recursive: bool = False) -> List[str]:
    """Return a sorted list of video files under *path* (file or directory)."""
    p = Path(path)
    if p.is_file():
        if p.suffix.lower() in VIDEO_EXTENSIONS:
            return [str(p)]
        raise ValueError(f"Unsupported extension: {p.suffix}")
    if not p.is_dir():
        raise FileNotFoundError(path)
    glob = p.rglob("*") if recursive else p.iterdir()
    return sorted(str(x) for x in glob if x.is_file() and x.suffix.lower() in VIDEO_EXTENSIONS)


def load_video_ffmpeg(path: str, img_size: int = IMG_SIZE) -> np.ndarray:
    """Decode all frames of *path* as a ``(T, H, W, 3) uint8`` array via ffmpeg."""
    cmd = ["ffmpeg", "-v", "error", "-i", path,
           "-vf", f"scale={img_size}:{img_size}",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if proc.returncode != 0:
        raise ValueError(f"ffmpeg failed for {path}: "
                         f"{proc.stderr.decode('utf-8', errors='ignore')[:300]}")
    frame_size = img_size * img_size * 3
    raw = proc.stdout
    if len(raw) < frame_size:
        raise ValueError(f"No frames decoded for {path}")
    n_frames = len(raw) // frame_size
    return np.frombuffer(raw[: n_frames * frame_size], dtype=np.uint8).reshape(
        n_frames, img_size, img_size, 3
    )


def sample_fixed_clip(
    frames: np.ndarray, clip_len: int, temporal_stride: int = 1
) -> np.ndarray:
    """Centre-crop or right-pad ``frames`` to exactly ``clip_len`` frames."""
    frames = frames[:: max(1, temporal_stride)]
    total  = frames.shape[0]
    if total >= clip_len:
        start = max(0, (total - clip_len) // 2)
        return frames[start : start + clip_len]
    pad = np.repeat(frames[-1:], clip_len - total, axis=0)
    return np.concatenate([frames, pad], axis=0)


def normalize_frames(frames: np.ndarray) -> torch.Tensor:
    """Convert ``(T, H, W, 3) uint8`` → ``(T, 3, H, W) float`` ImageNet-normalised."""
    x    = torch.from_numpy(frames.copy()).permute(0, 3, 1, 2).float() / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std  = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return (x - mean) / std


# ---------------------------------------------------------------------------
# Activation extraction (same hook pattern as extract_cnn2d_cnn3d.py)
# ---------------------------------------------------------------------------

def _leaf_modules(model: nn.Module) -> List[Tuple[str, nn.Module]]:
    """Return ``(qualified_name, module)`` for every leaf ``nn.Module``."""
    return [
        (name, mod)
        for name, mod in model.named_modules()
        if name and len(list(mod.children())) == 0
    ]


@torch.no_grad()
def extract_layer_activations(
    model: DinoV2TemporalTransformer,
    frames_tchw: torch.Tensor,
    device: torch.device,
) -> Dict[str, np.ndarray]:
    """Run a forward pass and return ``{layer_name: ndarray}`` for every leaf module.

    ``frames_tchw`` is the per-clip tensor ``(T, C, H, W)``; it is unsqueezed
    to ``(1, T, C, H, W)`` before being fed to the model.  Layer names use
    ``__`` instead of ``.`` so they are safe pickle dict keys.
    """
    activations: Dict[str, np.ndarray] = {}
    hooks = []

    def _make_hook(layer_name: str):
        def _hook(_mod, _inp, output):
            out = output[0] if isinstance(output, (tuple, list)) else output
            if isinstance(out, torch.Tensor):
                activations[layer_name.replace(".", "__")] = (
                    out.detach().float().cpu().numpy()
                )
        return _hook

    for name, mod in _leaf_modules(model):
        hooks.append(mod.register_forward_hook(_make_hook(name)))

    video_tensor = frames_tchw.unsqueeze(0).to(device)  # (1, T, C, H, W)
    _ = model(video_tensor)

    for h in hooks:
        h.remove()

    return activations


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Parse CLI args, load the trained checkpoint, and dump per-stimulus ``.pkl`` files."""
    parser = argparse.ArgumentParser(
        description="Extract DINOv2-temporal layer activations for stimulus videos."
    )
    parser.add_argument("--input",      required=True,
                        help="Stimulus video file or directory")
    parser.add_argument("--checkpoint", required=True,
                        help="Path to dinov2_temporal.pt checkpoint")
    parser.add_argument("--out_dir",    default="results/activations/dinov2_temporal",
                        help="Output directory for .pkl files")
    parser.add_argument("--num_frames", type=int, default=NUM_FRAMES)
    parser.add_argument("--img_size",   type=int, default=IMG_SIZE)
    parser.add_argument("--temporal_stride", type=int, default=1)
    parser.add_argument("--recursive",  action="store_true")
    parser.add_argument("--device",     default="auto", choices=["auto", "cuda", "cpu"])
    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
        if args.device == "auto" else args.device
    )

    print(f"Device: {device}")
    print("Loading model ...")
    model = DinoV2TemporalTransformer(num_classes=3, num_frames=args.num_frames).to(device)
    ckpt  = torch.load(args.checkpoint, map_location=device)
    state = ckpt.get("model_state_dict", ckpt.get("model", ckpt))
    model.load_state_dict(state)
    model.eval()
    print("Model loaded.\n")

    videos = iter_videos(args.input, recursive=args.recursive)
    if not videos:
        raise ValueError(f"No videos found in {args.input}")
    print(f"Found {len(videos)} videos.")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    entries = []
    for vpath in videos:
        frames  = load_video_ffmpeg(vpath, img_size=args.img_size)
        clip    = sample_fixed_clip(frames, clip_len=args.num_frames,
                                    temporal_stride=args.temporal_stride)
        x       = normalize_frames(clip)
        out     = extract_layer_activations(model, x, device)

        stem     = Path(vpath).stem
        pkl_path = out_dir / f"{stem}.pkl"
        with open(pkl_path, "wb") as f:
            pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)

        entries.append({"video": vpath, "pkl": str(pkl_path), "n_layers": len(out)})
        print(f"  {stem}  →  {pkl_path.name}  ({len(out)} layers)")

    summary_path = out_dir / "summary.json"
    with open(summary_path, "w") as f:
        json.dump({"model": "dinov2_temporal", "n_videos": len(entries),
                   "files": entries}, f, indent=2)
    print(f"\n[done] {len(entries)} .pkl files saved to {out_dir}/")
    print(f"       Summary: {summary_path}")


if __name__ == "__main__":
    main()
