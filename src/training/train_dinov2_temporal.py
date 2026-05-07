"""Train DINOv2 + temporal transformer on CAER for facial emotion recognition.

Requires ``torch >= 2.0``, ``torchvision``, and ``opencv-python``.

Usage::

    python train_dinov2_temporal.py \\
        --train_dir data/videos/caer/train \\
        --val_dir data/videos/caer/validation \\
        --out_dir models/checkpoints/dinov2

Paths can also be set via environment variables or by editing the defaults
in main() below.
"""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["BLIS_NUM_THREADS"] = "1"


import json
import math
import argparse
from pathlib import Path
from typing import List, Tuple, Dict

import cv2
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.amp import GradScaler, autocast
from torchvision import transforms

torch.set_num_threads(1)
torch.set_num_interop_threads(1)


VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


# =========================================================
# Video loading
# =========================================================

def sample_uniform_frame_indices(num_total_frames: int, num_samples: int) -> np.ndarray:
    """Return ``num_samples`` integer frame indices uniformly spaced over the video."""
    if num_total_frames <= 0:
        raise ValueError("num_total_frames must be > 0")
    num_samples = min(num_samples, num_total_frames)
    return np.linspace(0, num_total_frames - 1, num=num_samples, dtype=int)


def load_video_frames(video_path: str, num_frames: int = 16, to_rgb: bool = True) -> List[Image.Image]:
    """Decode ``num_frames`` evenly-spaced PIL frames from a video using OpenCV."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        raise RuntimeError(f"Video has no readable frames: {video_path}")

    target_indices = set(sample_uniform_frame_indices(total_frames, num_frames).tolist())

    frames = []
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx in target_indices:
            if to_rgb:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(frame))

        frame_idx += 1

    cap.release()

    if len(frames) == 0:
        raise RuntimeError(f"No frames extracted from video: {video_path}")

    return frames


# =========================================================
# Dataset
# =========================================================

class VideoFolderDataset(Dataset):
    """
    Expected structure::

        root/
            happy/
                x.mp4
            sad/
                y.mp4
            ...
    """

    def __init__(self, root_dir: str, num_frames: int = 16, image_size: int = 224,
                 augment: bool = False):
        self.root_dir = Path(root_dir)
        self.num_frames = num_frames

        class_names = sorted([d.name for d in self.root_dir.iterdir() if d.is_dir()])
        if not class_names:
            raise ValueError(f"No class folders found under {root_dir}")

        self.class_to_idx = {name: i for i, name in enumerate(class_names)}
        self.idx_to_class = {i: name for name, i in self.class_to_idx.items()}

        self.samples: List[Tuple[str, int]] = []
        for class_name in class_names:
            class_dir = self.root_dir / class_name
            for p in sorted(class_dir.rglob("*")):
                if p.suffix.lower() in VIDEO_EXTENSIONS:
                    self.samples.append((str(p), self.class_to_idx[class_name]))

        if not self.samples:
            raise ValueError(f"No videos found in {root_dir}")

        if augment:
            self.transform = transforms.Compose([
                transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.1),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225),
                ),
                transforms.RandomErasing(p=0.1, scale=(0.02, 0.1)),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225),
                ),
            ])

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        video_path, label = self.samples[idx]
        frames = load_video_frames(video_path, num_frames=self.num_frames)
        frame_tensors = [self.transform(frame) for frame in frames]
        video = torch.stack(frame_tensors, dim=0)  # [T, C, H, W]

        return {
            "video": video,
            "label": label,
            "path": video_path,
        }


def collate_videos(batch):
    """Stack a list of dataset items into a batch dict keyed ``video/label/path``."""
    videos = torch.stack([x["video"] for x in batch], dim=0)   # [B, T, C, H, W]
    labels = torch.tensor([x["label"] for x in batch], dtype=torch.long)
    paths = [x["path"] for x in batch]
    return {"video": videos, "label": labels, "path": paths}


# =========================================================
# Positional encoding
# =========================================================

class _LearnedTemporalPosEnc(nn.Module):
    """Learned 1-D positional embedding over up to ``max_len`` time steps."""

    def __init__(self, max_len: int, dim: int):
        super().__init__()
        self.pos_embed = nn.Parameter(torch.randn(1, max_len, dim) * 0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add a positional offset to every time step of ``x: [B, T, D]``."""
        T = x.size(1)
        return x + self.pos_embed[:, :T, :]


# =========================================================
# Model: Frozen DINOv2 + Temporal Transformer
# =========================================================

class DinoV2TemporalTransformer(nn.Module):
    """Frozen DINOv2 backbone + small temporal transformer with two heads.

    Each frame is encoded by DINOv2 (optionally frozen), projected to
    ``proj_dim``, prefixed with a learnable CLS token, and run through a
    small multi-layer transformer encoder.  The CLS output drives the
    video-level classifier and the per-frame outputs drive the frame-level
    classifier — both heads are jointly optimised in
    :func:`train_one_epoch`.
    """

    def __init__(
        self,
        num_classes: int,
        num_frames: int = 16,
        dino_model_name: str = "dinov2_vitb14",
        proj_dim: int = 256,
        num_layers: int = 2,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        freeze_dino: bool = True,
    ):
        super().__init__()

        # DINOv2 backbone
        self.dino = torch.hub.load("facebookresearch/dinov2", dino_model_name)

        with torch.no_grad():
            dummy = torch.randn(1, 3, 224, 224)
            dino_out = self.dino(dummy)
            dino_dim = dino_out.shape[-1]

        if freeze_dino:
            for p in self.dino.parameters():
                p.requires_grad = False

        self.num_frames = num_frames
        self.dino_dim = dino_dim
        self.proj_dim = proj_dim

        # Project DINO features before transformer
        self.frame_proj = nn.Linear(dino_dim, proj_dim)
        self.pos_enc = _LearnedTemporalPosEnc(max_len=num_frames + 1, dim=proj_dim)

        # CLS token for video-level summary
        self.cls_token = nn.Parameter(torch.randn(1, 1, proj_dim) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=proj_dim,
            nhead=num_heads,
            dim_feedforward=int(proj_dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )

        self.norm = nn.LayerNorm(proj_dim)

        # Heads
        self.frame_classifier = nn.Linear(proj_dim, num_classes)
        self.video_classifier = nn.Linear(proj_dim, num_classes)

    def extract_frame_features(self, video: torch.Tensor) -> torch.Tensor:
        """
        video: [B, T, C, H, W]
        returns: [B, T, D_dino]
        """
        B, T, C, H, W = video.shape
        flat = video.view(B * T, C, H, W)
        feats = self.dino(flat)              # [B*T, D_dino]
        feats = feats.view(B, T, -1)         # [B, T, D_dino]
        return feats

    def forward_features(self, video: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Returns:
            raw_frame_features: [B, T, D_dino]
            projected_frame_features: [B, T, D]
            transformer_tokens: [B, T+1, D]
            frame_embeddings: [B, T, D]
            video_embedding: [B, D]
        """
        raw_frame_features = self.extract_frame_features(video)          # [B, T, D_dino]
        projected = self.frame_proj(raw_frame_features)                  # [B, T, D]

        B, T, D = projected.shape

        cls = self.cls_token.expand(B, 1, D)                            # [B, 1, D]
        x = torch.cat([cls, projected], dim=1)                          # [B, T+1, D]
        x = self.pos_enc(x)

        x = self.temporal_transformer(x)                                # [B, T+1, D]
        x = self.norm(x)

        video_embedding = x[:, 0, :]                                    # CLS token
        frame_embeddings = x[:, 1:, :]                                  # frame tokens

        return {
            "raw_frame_features": raw_frame_features,
            "projected_frame_features": projected,
            "transformer_tokens": x,
            "frame_embeddings": frame_embeddings,
            "video_embedding": video_embedding,
        }

    def forward(self, video: torch.Tensor) -> Dict[str, torch.Tensor]:
        feats = self.forward_features(video)

        frame_logits = self.frame_classifier(feats["frame_embeddings"])  # [B, T, C]
        video_logits = self.video_classifier(feats["video_embedding"])   # [B, C]

        feats["frame_logits"] = frame_logits
        feats["video_logits"] = video_logits
        return feats


# =========================================================
# Learning rate scheduler with warmup
# =========================================================

def get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps):
    """Linear warm-up followed by a cosine decay to zero over training."""
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(
            max(1, num_training_steps - num_warmup_steps)
        )
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# =========================================================
# Train / eval
# =========================================================

def train_one_epoch(model, loader, optimizer, scheduler, scaler, device,
                    frame_loss_weight: float = 0.3, class_weights=None,
                    max_grad_norm: float = 1.0, label_smoothing: float = 0.1):
    """Train one epoch with mixed-precision; return ``(mean_loss, mean_acc)``.

    The total loss is ``video_loss + frame_loss_weight * frame_loss`` so the
    per-frame head is treated as auxiliary supervision.
    """
    model.train()

    total_loss = 0.0
    total_correct = 0
    total_items = 0

    ce_kwargs = {}
    if class_weights is not None:
        ce_kwargs["weight"] = class_weights.to(device)

    for batch in loader:
        videos = batch["video"].to(device)
        labels = batch["label"].to(device)

        optimizer.zero_grad(set_to_none=True)

        with autocast(device_type="cuda", dtype=torch.float16):
            out = model(videos)

            video_logits = out["video_logits"]                     # [B, C]
            frame_logits = out["frame_logits"]                     # [B, T, C]

            video_loss = F.cross_entropy(video_logits, labels,
                                         label_smoothing=label_smoothing, **ce_kwargs)

            B, T, C = frame_logits.shape
            repeated_labels = labels.unsqueeze(1).expand(B, T).reshape(B * T)
            frame_loss = F.cross_entropy(frame_logits.reshape(B * T, C), repeated_labels,
                                          label_smoothing=label_smoothing, **ce_kwargs)

            loss = video_loss + frame_loss_weight * frame_loss

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], max_grad_norm
        )
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        total_loss += loss.item() * labels.size(0)
        preds = video_logits.argmax(dim=1)
        total_correct += (preds == labels).sum().item()
        total_items += labels.size(0)

    return total_loss / total_items, total_correct / total_items


@torch.no_grad()
def evaluate(model, loader, device, frame_loss_weight: float = 0.3,
             class_weights=None):
    """Evaluate on a loader; return ``(mean_loss, video_acc, per_class_acc)``."""
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_items = 0
    all_preds = []
    all_labels = []

    ce_kwargs = {}
    if class_weights is not None:
        ce_kwargs["weight"] = class_weights.to(device)

    for batch in loader:
        videos = batch["video"].to(device)
        labels = batch["label"].to(device)

        with autocast(device_type="cuda", dtype=torch.float16):
            out = model(videos)

            video_logits = out["video_logits"]
            frame_logits = out["frame_logits"]

            video_loss = F.cross_entropy(video_logits, labels, **ce_kwargs)

            B, T, C = frame_logits.shape
            repeated_labels = labels.unsqueeze(1).expand(B, T).reshape(B * T)
            frame_loss = F.cross_entropy(frame_logits.reshape(B * T, C), repeated_labels,
                                          **ce_kwargs)

            loss = video_loss + frame_loss_weight * frame_loss

        total_loss += loss.item() * labels.size(0)
        preds = video_logits.argmax(dim=1)
        total_correct += (preds == labels).sum().item()
        total_items += labels.size(0)
        all_preds.append(preds.cpu())
        all_labels.append(labels.cpu())

    all_preds = torch.cat(all_preds)
    all_labels = torch.cat(all_labels)

    # Per-class accuracy
    num_classes = video_logits.size(1)
    per_class_acc = {}
    for c in range(num_classes):
        mask = all_labels == c
        if mask.sum() > 0:
            per_class_acc[c] = (all_preds[mask] == c).float().mean().item()

    return total_loss / total_items, total_correct / total_items, per_class_acc


# =========================================================
# RSA helpers
# =========================================================

@torch.no_grad()
def extract_video_embeddings(model, loader, device, embedding_key: str = "video_embedding"):
    """Run the loader through the model and return ``(embeddings, paths, labels)``.

    ``embedding_key`` selects which slot of ``forward_features`` to return —
    ``"video_embedding"`` (CLS) or ``"frame_embeddings"`` (mean over frames
    happens here implicitly only if the caller post-processes).
    """
    model.eval()

    all_embs = []
    all_paths = []
    all_labels = []

    for batch in loader:
        videos = batch["video"].to(device)
        labels = batch["label"]

        with autocast(device_type="cuda", dtype=torch.float16):
            out = model.forward_features(videos)
        emb = out[embedding_key].float().cpu().numpy()

        all_embs.append(emb)
        all_paths.extend(batch["path"])
        all_labels.append(labels.numpy())

    embeddings = np.concatenate(all_embs, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    return embeddings, all_paths, labels


def cosine_rdm(features: np.ndarray) -> np.ndarray:
    """Cosine-distance RDM (1 - cosine similarity) on a ``(N, D)`` matrix."""
    x = torch.tensor(features, dtype=torch.float32)
    x = F.normalize(x, dim=1)
    sim = x @ x.T
    return (1.0 - sim).cpu().numpy()


def correlation_rdm(features: np.ndarray) -> np.ndarray:
    """Correlation-distance RDM (1 - Pearson r) on a ``(N, D)`` matrix."""
    corr = np.corrcoef(features)
    return 1.0 - corr


# =========================================================
# Save predictions per frame for each video
# =========================================================

@torch.no_grad()
def save_predictions_json(model, loader, device, output_json: str, idx_to_class: Dict[int, str] | None = None):
    """Write per-frame and per-video predictions + probabilities for the loader."""
    model.eval()
    results = []

    for batch in loader:
        videos = batch["video"].to(device)
        labels = batch["label"].cpu().numpy()
        paths = batch["path"]

        with autocast(device_type="cuda", dtype=torch.float16):
            out = model(videos)

        frame_logits = out["frame_logits"].float()    # [B, T, C]
        video_logits = out["video_logits"].float()    # [B, C]

        frame_probs = torch.softmax(frame_logits, dim=-1)
        video_probs = torch.softmax(video_logits, dim=-1)

        frame_preds = frame_probs.argmax(dim=-1)   # [B, T]
        video_preds = video_probs.argmax(dim=-1)   # [B]

        for i in range(videos.size(0)):
            item = {
                "video": paths[i],
                "true_label_index": int(labels[i]),
                "true_label_name": idx_to_class[int(labels[i])] if idx_to_class is not None else str(int(labels[i])),
                "video_prediction_index": int(video_preds[i].cpu().item()),
                "video_prediction_name": (
                    idx_to_class[int(video_preds[i].cpu().item())]
                    if idx_to_class is not None else str(int(video_preds[i].cpu().item()))
                ),
                "video_probabilities": video_probs[i].cpu().tolist(),
                "frame_predictions_index": frame_preds[i].cpu().tolist(),
                "frame_predictions_name": (
                    [idx_to_class[int(x)] for x in frame_preds[i].cpu().tolist()]
                    if idx_to_class is not None else [str(int(x)) for x in frame_preds[i].cpu().tolist()]
                ),
                "frame_probabilities": frame_probs[i].cpu().tolist(),
            }
            results.append(item)

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"Saved predictions to: {output_json}")


# =========================================================
# Compute class weights for imbalanced data
# =========================================================

def compute_class_weights(dataset: VideoFolderDataset) -> torch.Tensor:
    """Inverse-frequency class weights normalised to sum to ``n_classes``."""
    counts = np.zeros(len(dataset.class_to_idx))
    for _, label in dataset.samples:
        counts[label] += 1
    # inverse frequency weighting, normalized
    weights = 1.0 / counts
    weights = weights / weights.sum() * len(weights)
    return torch.tensor(weights, dtype=torch.float32)


# =========================================================
# Main
# =========================================================

def main():
    """Train DINOv2-temporal on CAER, save best checkpoint, dump RSA artefacts."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_dir", type=str, required=True, help="CAER train directory")
    parser.add_argument("--val_dir", type=str, required=True, help="CAER validation directory")
    parser.add_argument("--out_dir", type=str, default="models/checkpoints/dinov2")
    parser.add_argument("--num_frames", type=int, default=16)
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--warmup_epochs", type=int, default=2)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ---------- datasets ----------
    train_ds = VideoFolderDataset(args.train_dir, num_frames=args.num_frames,
                                  image_size=args.image_size, augment=True)
    val_ds = VideoFolderDataset(args.val_dir, num_frames=args.num_frames,
                                image_size=args.image_size, augment=False)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4,
        pin_memory=True, collate_fn=collate_videos, persistent_workers=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=4,
        pin_memory=True, collate_fn=collate_videos, persistent_workers=True,
    )

    num_classes = len(train_ds.class_to_idx)
    print(f"Classes: {train_ds.class_to_idx}")
    print(f"Train videos: {len(train_ds)}, Val videos: {len(val_ds)}")

    # ---------- class weights ----------
    class_weights = compute_class_weights(train_ds)
    print(f"Class weights: {class_weights.tolist()}")

    # ---------- model ----------
    model = DinoV2TemporalTransformer(
        num_classes=num_classes, num_frames=args.num_frames,
        dino_model_name="dinov2_vitb14", proj_dim=256, num_layers=2,
        num_heads=8, mlp_ratio=4.0, dropout=0.2, freeze_dino=True,
    ).to(device)

    # Separate weight decay for bias/norm vs other params
    no_decay = {"bias", "LayerNorm.weight", "LayerNorm.bias", "norm", "pos_embed"}
    param_groups = [
        {
            "params": [p for n, p in model.named_parameters()
                       if p.requires_grad and not any(nd in n for nd in no_decay)],
            "weight_decay": 1e-2,
        },
        {
            "params": [p for n, p in model.named_parameters()
                       if p.requires_grad and any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]

    optimizer = torch.optim.AdamW(param_groups, lr=args.lr)

    # ---------- scheduler ----------
    steps_per_epoch = len(train_loader)
    total_steps = args.num_epochs * steps_per_epoch
    warmup_steps = args.warmup_epochs * steps_per_epoch
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    # ---------- mixed precision ----------
    scaler = GradScaler("cuda")

    # ---------- training loop ----------
    best_val_acc = -1.0
    best_ckpt = out_dir / "best_model.pt"

    for epoch in range(args.num_epochs):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, scheduler, scaler, device,
            frame_loss_weight=0.3, class_weights=class_weights,
            max_grad_norm=1.0, label_smoothing=0.1,
        )
        val_loss, val_acc, per_class_acc = evaluate(
            model, val_loader, device, frame_loss_weight=0.3, class_weights=class_weights,
        )

        current_lr = optimizer.param_groups[0]["lr"]
        per_class_str = " | ".join(
            f"{train_ds.idx_to_class[c]}={acc:.4f}" for c, acc in per_class_acc.items()
        )

        print(
            f"Epoch {epoch+1:02d}/{args.num_epochs} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | "
            f"lr={current_lr:.6f} | {per_class_str}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_to_idx": train_ds.class_to_idx,
                    "config": {
                        "num_classes": num_classes,
                        "num_frames": args.num_frames,
                        "image_size": args.image_size,
                        "proj_dim": 256,
                    },
                },
                best_ckpt,
            )
            print(f"  -> New best model saved (val_acc={val_acc:.4f})")

    print(f"\nBest val acc: {best_val_acc:.4f}")
    print(f"Saved best checkpoint to: {best_ckpt}")

    # ---------- load best & extract embeddings ----------
    ckpt = torch.load(best_ckpt, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Save video embeddings for RSA
    val_embeddings, val_paths, val_labels = extract_video_embeddings(
        model, val_loader, device=device, embedding_key="video_embedding",
    )

    np.save(out_dir / "val_video_embeddings.npy", val_embeddings)
    np.save(out_dir / "val_labels.npy", val_labels)

    with open(out_dir / "val_paths.txt", "w", encoding="utf-8") as f:
        for p in val_paths:
            f.write(p + "\n")

    rdm_cos = cosine_rdm(val_embeddings)
    rdm_corr = correlation_rdm(val_embeddings)

    np.save(out_dir / "val_rdm_cosine.npy", rdm_cos)
    np.save(out_dir / "val_rdm_correlation.npy", rdm_corr)

    # Save per-frame and per-video predictions
    save_predictions_json(
        model=model, loader=val_loader, device=device,
        output_json=str(out_dir / "val_predictions_per_frame.json"),
        idx_to_class=val_ds.idx_to_class,
    )

    print("Done.")
    print("Embeddings shape:", val_embeddings.shape)
    print("Cosine RDM shape:", rdm_cos.shape)
    print("Correlation RDM shape:", rdm_corr.shape)


if __name__ == "__main__":
    main()
