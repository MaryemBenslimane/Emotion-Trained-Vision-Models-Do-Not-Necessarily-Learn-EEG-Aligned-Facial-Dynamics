"""Random-initialisation control: DINOv2 + temporal transformer.

Builds the same DINOv2-temporal architecture used in
``src/training/train_dinov2_temporal.py`` but re-initialises *every* trainable
parameter from a fixed seed (the DINOv2 backbone too).  It then runs a forward
pass over the N stimulus videos, captures per-layer activations via forward
hooks, builds a stacked correlation-distance RDM, and dumps the result so it
can be compared to the trained model in the cross-validated delta analyses.

Output
------
``<output_dir>/seed_<seed>/layer_rdms_stacked.npy``  -- (n_stim, n_stim, n_layers)
``<output_dir>/seed_<seed>/layer_rdms_stacked.json`` -- layer order + paths

Usage
-----
::

    python random_controls.py \\
        --seed 42 \\
        --video_dir data/videos \\
        --output_dir results/activations/random_controls
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

try:
    import cv2
    _HAVE_CV2 = True
except ImportError:
    _HAVE_CV2 = False

NUM_FRAMES  = 16
IMG_SIZE    = 224
PROJ_DIM    = 256
NUM_LAYERS  = 2
NUM_HEADS   = 8
NUM_CLASSES = 3


# ---------------------------------------------------------------------------
# Model definition (matches DINOv2 temporal transformer used in the paper)
# ---------------------------------------------------------------------------

class _LearnedTemporalPosEnc(nn.Module):
    """Learned 1-D temporal positional embedding added to a token sequence."""

    def __init__(self, max_len: int, dim: int):
        super().__init__()
        self.pos_embed = nn.Parameter(torch.randn(1, max_len, dim) * 0.02)

    def forward(self, x):
        return x + self.pos_embed[:, :x.size(1), :]


class DinoV2TemporalTransformer(nn.Module):
    """DINOv2 backbone + small temporal transformer (random-init copy).

    Identical structure to the trained model in
    ``src/training/train_dinov2_temporal.py``; instantiated here to be reset to
    a deterministic random initialisation by :func:`randomize_all_weights`.
    """

    def __init__(self, num_classes=3, num_frames=16, dino_model_name="dinov2_vitb14",
                 proj_dim=256, num_layers=2, num_heads=8, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        self.dino = torch.hub.load("facebookresearch/dinov2", dino_model_name)
        with torch.no_grad():
            dino_dim = self.dino(torch.randn(1, 3, 224, 224)).shape[-1]
        self.num_frames   = num_frames
        self.frame_proj   = nn.Linear(dino_dim, proj_dim)
        self.pos_enc      = _LearnedTemporalPosEnc(num_frames + 1, proj_dim)
        self.cls_token    = nn.Parameter(torch.randn(1, 1, proj_dim) * 0.02)
        encoder_layer     = nn.TransformerEncoderLayer(
            d_model=proj_dim, nhead=num_heads,
            dim_feedforward=int(proj_dim * mlp_ratio),
            dropout=dropout, activation="gelu",
            batch_first=True, norm_first=True,
        )
        self.temporal_transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm             = nn.LayerNorm(proj_dim)
        self.frame_classifier = nn.Linear(proj_dim, num_classes)
        self.video_classifier = nn.Linear(proj_dim, num_classes)

    def forward(self, video):
        B, T, C, H, W = video.shape
        feats = self.dino(video.view(B * T, C, H, W)).view(B, T, -1)
        proj  = self.frame_proj(feats)
        cls   = self.cls_token.expand(B, 1, -1)
        x     = self.pos_enc(torch.cat([cls, proj], dim=1))
        x     = self.norm(self.temporal_transformer(x))
        return {
            "video_logits": self.video_classifier(x[:, 0, :]),
            "frame_logits": self.frame_classifier(x[:, 1:, :]),
        }


def randomize_all_weights(model: nn.Module, seed: int) -> None:
    """Re-initialise every trainable parameter from a fixed seed.

    Sets ``Linear`` weights with Xavier-uniform init and zero bias,
    ``LayerNorm`` to identity, ``MultiheadAttention`` to Xavier-uniform, and
    falls back to Xavier-uniform / Normal for any remaining parameters whose
    grad-fn is empty.  Called once before extraction to make the random
    control deterministic given ``seed``.
    """
    torch.manual_seed(seed)
    for module in model.modules():
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)
        elif isinstance(module, nn.MultiheadAttention):
            for p in module.parameters(recurse=False):
                if p.dim() >= 2:
                    nn.init.xavier_uniform_(p)
                else:
                    nn.init.zeros_(p)
    for p in model.parameters():
        if p.dim() >= 2 and p.grad_fn is None:
            try:
                nn.init.xavier_uniform_(p)
            except Exception:
                nn.init.normal_(p, std=0.02)


# ---------------------------------------------------------------------------
# Activation hooks
# ---------------------------------------------------------------------------

def _to_f32(output) -> np.ndarray:
    """Detach + move-to-CPU + cast-to-float32 + numpy; tuple-aware."""
    if isinstance(output, (tuple, list)):
        output = output[0]
    return output.detach().cpu().to(torch.float32).numpy()


class ActivationCollector:
    """Forward-hook collector that stashes the latest output of each named module."""

    def __init__(self, modules: Dict[str, nn.Module]):
        self.current = {}
        self.handles = [m.register_forward_hook(self._hook(n)) for n, m in modules.items()]

    def _hook(self, name):
        """Return a forward-hook closure that writes ``output → self.current[name]``."""
        def fn(_m, _i, out): self.current[name] = _to_f32(out)
        return fn

    def clear(self):
        """Forget the activations from the previous forward pass."""
        self.current = {}

    def remove(self):
        """Remove all forward-hook handles registered in :meth:`__init__`."""
        for h in self.handles: h.remove()
        self.handles = []


def build_layer_map(model):
    """Return ``{layer_name: nn.Module}`` for the layers we want to record.

    Covers every DINOv2 backbone block, the projection layer, the positional
    encoding, every temporal-transformer layer, and the two classifier heads.
    The ordering of keys is the order in which activations are written.
    """
    m = {}
    for i, block in enumerate(model.dino.blocks):
        m[f"dino_blocks_{i}"] = block
    m["dino_norm"]   = model.dino.norm
    m["frame_proj"]  = model.frame_proj
    m["pos_enc"]     = model.pos_enc
    for i, layer in enumerate(model.temporal_transformer.layers):
        m[f"temporal_transformer_layers_{i}"] = layer
    m["temporal_norm"]    = model.norm
    m["frame_classifier"] = model.frame_classifier
    m["video_classifier"] = model.video_classifier
    return m


# ---------------------------------------------------------------------------
# Video loading
# ---------------------------------------------------------------------------

def load_frames(video_path: str, num_frames: int = 16) -> List[Image.Image]:
    """Sample ``num_frames`` PIL frames uniformly along the video timeline."""
    if _HAVE_CV2:
        cap   = cv2.VideoCapture(str(video_path))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        target = set(np.linspace(0, total - 1, num=min(num_frames, total), dtype=int).tolist())
        frames, fi = [], 0
        while True:
            ret, frame = cap.read()
            if not ret: break
            if fi in target:
                frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            fi += 1
        cap.release()
    else:
        from torchvision.io import read_video
        video, _, _ = read_video(str(video_path), pts_unit="sec")
        total   = video.shape[0]
        indices = np.linspace(0, total - 1, num=min(num_frames, total), dtype=int)
        frames  = [Image.fromarray(video[int(i)].numpy()) for i in indices]
    return frames


class StimulusDataset(Dataset):
    """Loads each stimulus as a normalised ``(num_frames, 3, img_size, img_size)`` tensor."""

    def __init__(self, paths, num_frames=16, img_size=224):
        self.paths      = paths
        self.num_frames = num_frames
        self.transform  = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])

    def __len__(self): return len(self.paths)

    def __getitem__(self, idx):
        frames = load_frames(self.paths[idx], self.num_frames)
        video  = torch.stack([self.transform(f) for f in frames], dim=0)
        return {"video": video, "index": idx}


def collate_fn(batch):
    """Stack ``video`` and ``index`` fields from a list of dataset items."""
    return {
        "video": torch.stack([b["video"] for b in batch], dim=0),
        "index": torch.tensor([b["index"] for b in batch], dtype=torch.long),
    }


# ---------------------------------------------------------------------------
# RDM helpers
# ---------------------------------------------------------------------------

def correlation_rdm(features: np.ndarray) -> np.ndarray:
    """Pearson correlation-distance RDM from a ``(N, D)`` feature matrix."""
    rdm = 1.0 - np.corrcoef(features.astype(np.float64))
    return np.nan_to_num(rdm, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def flatten_for_rdm(layer_name: str, act: np.ndarray) -> np.ndarray:
    """Reduce a layer activation tensor to a 2-D ``(N, D)`` feature matrix.

    For 3-D transformer outputs ``(N, T, D)``, the CLS token (``[:, 0, :]``)
    is concatenated with the mean of the patch/frame tokens; for spatial
    4-D activations ``(N, C, H, W)`` we mean-pool over channels and spatial
    axes; everything else is flattened.
    """
    N = act.shape[0]
    if act.ndim == 2:
        return act
    if act.ndim == 3:
        if "temporal_transformer" in layer_name or layer_name == "temporal_norm":
            return np.concatenate([act[:, 0, :], act[:, 1:, :].mean(axis=1)], axis=1)
        return act.mean(axis=1)
    if act.ndim == 4:
        return act.mean(axis=(1, 2))
    return act.reshape(N, -1)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    """Build the random-init model, run extraction, save stacked layer RDMs."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--video_dir", type=str, default="data/videos",
                        help="Directory containing stimulus .mp4 files")
    parser.add_argument("--output_dir", type=str, default="results/activations/random_controls",
                        help="Output directory; seed sub-directory is created automatically")
    args = parser.parse_args()

    seed = args.seed
    device = "cuda" if torch.cuda.is_available() else "cpu"

    out_dir = Path(args.output_dir)
    seed_dir = out_dir / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)

    print(f"Seed {seed}  ->  {seed_dir}", flush=True)
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Build and randomize model
    print("Building model...", flush=True)
    model = DinoV2TemporalTransformer(
        num_classes=NUM_CLASSES, num_frames=NUM_FRAMES,
        dino_model_name="dinov2_vitb14", proj_dim=PROJ_DIM,
        num_layers=NUM_LAYERS, num_heads=NUM_HEADS,
    ).to(device)
    randomize_all_weights(model, seed=seed)
    model.eval()

    # Dataset
    stims_dir = Path(args.video_dir)
    video_paths = [str(p) for p in sorted(stims_dir.glob("*.mp4"))]
    print(f"Videos: {len(video_paths)}", flush=True)
    dataset = StimulusDataset(video_paths, num_frames=NUM_FRAMES, img_size=IMG_SIZE)
    loader  = DataLoader(dataset, batch_size=2, shuffle=False,
                         num_workers=0, collate_fn=collate_fn)

    # Hooks
    layer_map   = build_layer_map(model)
    collector   = ActivationCollector(layer_map)
    layer_names = list(layer_map.keys())

    # Forward pass
    print("Extracting activations...", flush=True)
    n_stimuli  = len(video_paths)
    layer_acts: Dict[str, list] = {n: [] for n in layer_names}

    with torch.no_grad():
        for batch in loader:
            videos  = batch["video"].to(device)
            indices = batch["index"].cpu().numpy()
            B, T    = videos.shape[:2]
            collector.clear()
            _ = model(videos)
            for lname in layer_names:
                act = collector.current[lname]
                if act.shape[0] == B * T:
                    act = act.reshape(B, T, *act.shape[1:])
                layer_acts[lname].append((indices.copy(), act.astype(np.float32)))
            print(f"  stimuli {list(indices)}", flush=True)

    collector.remove()

    # Reassemble in order
    layer_activations: Dict[str, np.ndarray] = {}
    for lname in layer_names:
        chunks = layer_acts[lname]
        first  = chunks[0][1]
        full   = np.zeros((n_stimuli,) + first.shape[1:], dtype=np.float32)
        for idxs, act in chunks:
            for local_i, global_i in enumerate(idxs):
                full[global_i] = act[local_i]
        layer_activations[lname] = full

    # Compute stacked RDMs (n_stimuli, n_stimuli, n_layers)
    print("Computing RDMs...", flush=True)
    layer_order = sorted(layer_activations.keys())
    n_layers    = len(layer_order)
    rdm_stack   = np.zeros((n_stimuli, n_stimuli, n_layers), dtype=np.float32)
    for li, lname in enumerate(layer_order):
        flat            = flatten_for_rdm(lname, layer_activations[lname])
        rdm_stack[:, :, li] = correlation_rdm(flat)
    print(f"  RDM stack: {rdm_stack.shape}", flush=True)

    np.save(seed_dir / "layer_rdms_stacked.npy", rdm_stack)
    with open(seed_dir / "layer_rdms_stacked.json", "w") as f:
        json.dump({
            "seed": seed,
            "shape": list(rdm_stack.shape),
            "layer_order": layer_order,
            "stimulus_paths": video_paths,
        }, f, indent=2)

    print(f"Saved: {seed_dir / 'layer_rdms_stacked.npy'}", flush=True)
    print("Done.", flush=True)


if __name__ == "__main__":
    main()
