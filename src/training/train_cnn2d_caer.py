"""Train the CNN-2D (ResNet18 + GRU) or CNN-3D model on the CAER dataset.

Model selection is via --model flag (cnn2d or cnn3d).

Usage::

    python train_cnn2d_caer.py \\
        --data /path/to/caer \\
        --model cnn2d \\
        --epochs 50 \\
        --save_dir models/checkpoints
"""

import argparse
import os
from typing import Dict, Tuple
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.metrics import f1_score, confusion_matrix
import numpy as np

from src.data.video_dataset import CAERVideoDataset
from src.training.model_architectures import Small3DCNN, ResNet2DTemporal


class FocalCrossEntropy(nn.Module):
    """Cross-entropy with focal modulation for class-imbalance robustness."""

    def __init__(self, gamma: float = 2.0, class_weights: torch.Tensor | None = None):
        super().__init__()
        self.gamma = gamma
        self.class_weights = class_weights

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=1)
        probs = log_probs.exp()
        ce = F.nll_loss(log_probs, targets, weight=self.class_weights, reduction="none")
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1).clamp(min=1e-8, max=1.0)
        loss = ((1.0 - pt) ** self.gamma) * ce
        return loss.mean()


def accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """Top-1 classification accuracy as a Python float in [0, 1]."""
    preds = logits.argmax(dim=1)
    return (preds == targets).float().mean().item()


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    model_type: str,
    train: bool,
    use_amp: bool = False,
    scaler: torch.amp.GradScaler | None = None,
) -> Dict[str, float]:
    """Run one full epoch (train or eval) and return aggregated metrics.

    Returned dict carries ``loss``, ``acc``, weighted/macro F1, balanced recall
    and the 3x3 confusion matrix.  When ``model_type == "cnn3d"``, frames are
    permuted from ``(B, T, C, H, W)`` to ``(B, C, T, H, W)`` before the
    forward pass.
    """
    if train:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_acc = 0.0
    n_batches = 0
    all_preds = []
    all_targets = []

    for frames, labels in loader:
        labels = labels.to(device)

        if model_type == "cnn3d":
            # frames: (B, T, C, H, W) -> (B, C, T, H, W)
            frames = frames.permute(0, 2, 1, 3, 4).contiguous()
        frames = frames.to(device)

        with torch.set_grad_enabled(train):
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(frames)
                loss = criterion(logits, labels)

            if train:
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None and use_amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

        total_loss += loss.item()
        total_acc += accuracy(logits, labels)
        n_batches += 1

        all_preds.append(logits.argmax(dim=1).cpu().numpy())
        all_targets.append(labels.cpu().numpy())

    # Compute confusion matrix on full epoch
    all_preds = np.concatenate(all_preds)
    all_targets = np.concatenate(all_targets)
    cm = confusion_matrix(all_targets, all_preds, labels=[0, 1, 2])
    f1_weighted = f1_score(all_targets, all_preds, average="weighted", zero_division=0)
    f1_macro = f1_score(all_targets, all_preds, average="macro", zero_division=0)
    recalls = cm.diagonal() / np.clip(cm.sum(axis=1), a_min=1, a_max=None)
    balanced_recall = float(recalls.mean())

    return {
        "loss": total_loss / max(1, n_batches),
        "acc": total_acc / max(1, n_batches),
        "f1": float(f1_weighted),
        "f1_macro": float(f1_macro),
        "balanced_recall": balanced_recall,
        "confusion_matrix": cm,
    }


def main() -> None:
    """Parse CLI args, train the chosen model with early stopping, evaluate on test."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="CAER dataset root path")
    parser.add_argument("--model", default="cnn3d", choices=["cnn3d", "cnn2d"])
    parser.add_argument("--temporal", default="gru", choices=["mean", "gru"], help="Only for cnn2d")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--amp", action="store_true", help="Enable automatic mixed precision on CUDA")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--test_ratio", type=float, default=0.15)
    parser.add_argument("--save_dir", default="models/checkpoints")
    parser.add_argument("--hflip", type=float, default=0.2)
    parser.add_argument("--temporal_stride", type=int, default=1)
    parser.add_argument("--max_frames", type=int, default=None)
    parser.add_argument("--clip_len", type=int, default=16, help="Only for CAER video clips")
    parser.add_argument("--caer_temporal_jitter", action="store_true", help="Enable random temporal clip start for CAER train split")
    parser.add_argument("--caer_augment", action="store_true", help="Enable train-time CAER color/blur/noise augmentation")
    parser.add_argument("--caer_center_crop_ratio", type=float, default=1.0, help="Center crop ratio for CAER frames, in [0.5,1.0]")
    parser.add_argument("--caer_face_crop", action="store_true", help="Use OpenCV face-centered crop for CAER (fallbacks to center crop)")
    parser.add_argument("--caer_face_expand", type=float, default=1.3, help="Face crop expansion factor")
    parser.add_argument("--caer_face_detect_interval", type=int, default=4, help="Run face detection every N frames")
    parser.add_argument("--caer_color_jitter", type=float, default=0.2, help="Train-only CAER color jitter strength")
    parser.add_argument("--caer_blur_prob", type=float, default=0.15, help="Train-only CAER gaussian blur probability")
    parser.add_argument("--caer_noise_std", type=float, default=0.02, help="Train-only CAER additive noise std")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--weighted_sampler", action="store_true", help="Use weighted random sampling for train set")
    parser.add_argument(
        "--class_weight",
        action="store_true",
        help="Use inverse-frequency class weights for loss",
    )
    parser.add_argument(
        "--focal_gamma",
        type=float,
        default=0.0,
        help="If > 0, use focal cross-entropy with this gamma.",
    )
    parser.add_argument(
        "--monitor",
        default="val_macro_f1",
        choices=["val_loss", "val_macro_f1", "val_balanced_recall"],
        help="Validation metric used for checkpointing and early stopping.",
    )
    parser.add_argument("--early_stop_patience", type=int, default=10, help="Early stopping patience (epochs)")
    parser.add_argument(
        "--min_train_samples_per_class",
        type=int,
        default=5,
        help="Fail if any class has fewer than this many training samples.",
    )
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train_ds = CAERVideoDataset(
        args.data,
        split="train",
        hflip_prob=args.hflip,
        temporal_stride=args.temporal_stride,
        clip_len=args.clip_len,
        seed=args.seed,
        temporal_jitter=args.caer_temporal_jitter,
        augment=args.caer_augment,
        center_crop_ratio=args.caer_center_crop_ratio,
        face_crop=args.caer_face_crop,
        face_expand=args.caer_face_expand,
        face_detect_interval=args.caer_face_detect_interval,
        color_jitter=args.caer_color_jitter,
        blur_prob=args.caer_blur_prob,
        noise_std=args.caer_noise_std,
    )
    val_ds = CAERVideoDataset(
        args.data,
        split="validation",
        hflip_prob=0.0,
        temporal_stride=args.temporal_stride,
        clip_len=args.clip_len,
        seed=args.seed,
        temporal_jitter=False,
        augment=False,
        center_crop_ratio=args.caer_center_crop_ratio,
        face_crop=args.caer_face_crop,
        face_expand=args.caer_face_expand,
        face_detect_interval=args.caer_face_detect_interval,
        color_jitter=0.0,
        blur_prob=0.0,
        noise_std=0.0,
    )
    test_ds = CAERVideoDataset(
        args.data,
        split="test",
        hflip_prob=0.0,
        temporal_stride=args.temporal_stride,
        clip_len=args.clip_len,
        seed=args.seed,
        temporal_jitter=False,
        augment=False,
        center_crop_ratio=args.caer_center_crop_ratio,
        face_crop=args.caer_face_crop,
        face_expand=args.caer_face_expand,
        face_detect_interval=args.caer_face_detect_interval,
        color_jitter=0.0,
        blur_prob=0.0,
        noise_std=0.0,
    )
    train_counts = Counter(label for _, label in train_ds.samples)
    val_counts = Counter(label for _, label in val_ds.samples)
    test_counts = Counter(label for _, label in test_ds.samples)
    print(f"Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")
    print(f"Class counts (train): {dict(train_counts)}")
    print(f"Class counts (val): {dict(val_counts)}")
    print(f"Class counts (test): {dict(test_counts)}")

    if args.model == "cnn3d":
        model = Small3DCNN(num_classes=3)
        model_type = "cnn3d"
    else:
        model = ResNet2DTemporal(num_classes=3, temporal=args.temporal)
        model_type = "cnn2d"

    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested (--device cuda) but no CUDA device is available.")
        device = torch.device("cuda")
    elif args.device == "cpu":
        device = torch.device("cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    use_amp = bool(args.amp and device.type == "cuda")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    print(f"Device: {device.type} | AMP: {use_amp}")

    model = model.to(device)

    train_labels = [label for _, label in train_ds.samples]

    sampler = None
    shuffle_train = True
    if args.weighted_sampler:
        label_counts = Counter(train_labels)
        sample_weights = [1.0 / max(1, label_counts[y]) for y in train_labels]
        sampler = WeightedRandomSampler(
            weights=torch.tensor(sample_weights, dtype=torch.double),
            num_samples=len(sample_weights),
            replacement=True,
        )
        shuffle_train = False
        print(f"Weighted sampler enabled with class counts: {dict(label_counts)}")

    loader_num_workers = max(0, args.num_workers)
    pin_memory = device.type == "cuda"
    persistent_workers = loader_num_workers > 0
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch,
        shuffle=shuffle_train,
        sampler=sampler,
        num_workers=loader_num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch,
        shuffle=False,
        num_workers=loader_num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch,
        shuffle=False,
        num_workers=loader_num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )

    class_weights = None
    if args.class_weight or args.focal_gamma > 0:
        counts = torch.zeros(3, dtype=torch.long)
        for label in train_labels:
            counts[label] += 1

        weights = (counts.sum() / counts.clamp(min=1)).to(torch.float32)
        weights = weights / weights.sum() * 3.0
        print(f"Class weights: {weights}")

        if args.class_weight:
            class_weights = weights.to(device)

    if args.focal_gamma > 0:
        criterion = FocalCrossEntropy(gamma=args.focal_gamma, class_weights=class_weights)
        print(f"Using focal loss with gamma={args.focal_gamma}")
    elif class_weights is not None:
        criterion = nn.CrossEntropyLoss(weight=class_weights)
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    os.makedirs(args.save_dir, exist_ok=True)
    best_val_loss = float("inf")
    best_monitor = -float("inf")
    patience_counter = 0
    best_ckpt_path = os.path.join(args.save_dir, f"best_{args.model}_{args.temporal}.pt")
    best_epoch = -1
    scaler = torch.amp.GradScaler(device=device.type, enabled=use_amp)

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(
            model, train_loader, criterion, optimizer, device, model_type, train=True, use_amp=use_amp, scaler=scaler
        )
        val_metrics = run_epoch(
            model, val_loader, criterion, optimizer, device, model_type, train=False, use_amp=use_amp, scaler=None
        )

        print(
            f"Epoch {epoch:02d} | "
            f"train loss {train_metrics['loss']:.4f} acc {train_metrics['acc']:.4f} "
            f"f1w {train_metrics['f1']:.4f} f1m {train_metrics['f1_macro']:.4f} brec {train_metrics['balanced_recall']:.4f} | "
            f"val loss {val_metrics['loss']:.4f} acc {val_metrics['acc']:.4f} "
            f"f1w {val_metrics['f1']:.4f} f1m {val_metrics['f1_macro']:.4f} brec {val_metrics['balanced_recall']:.4f}"
        )

        if args.monitor == "val_loss":
            improved = val_metrics["loss"] < best_val_loss
            monitor_value = -val_metrics["loss"]
            monitor_text = f"val_loss={val_metrics['loss']:.4f}"
        elif args.monitor == "val_balanced_recall":
            improved = val_metrics["balanced_recall"] > best_monitor
            monitor_value = val_metrics["balanced_recall"]
            monitor_text = f"val_brec={val_metrics['balanced_recall']:.4f}"
        else:
            improved = val_metrics["f1_macro"] > best_monitor
            monitor_value = val_metrics["f1_macro"]
            monitor_text = f"val_f1_macro={val_metrics['f1_macro']:.4f}"

        if improved:
            best_val_loss = min(best_val_loss, val_metrics["loss"])
            best_monitor = max(best_monitor, monitor_value)
            patience_counter = 0
            best_epoch = epoch
            torch.save({
                "model": model.state_dict(),
                "epoch": epoch,
                "val_loss": best_val_loss,
                "val_acc": val_metrics["acc"],
                "val_f1": val_metrics["f1"],
                "val_f1_macro": val_metrics["f1_macro"],
                "val_balanced_recall": val_metrics["balanced_recall"],
                "device": device.type,
                "dataset": "caer",
                "args": vars(args),
            }, best_ckpt_path)
            print(f"Saved best checkpoint: {best_ckpt_path} (epoch={epoch}, {monitor_text})")
        else:
            patience_counter += 1
            if patience_counter >= args.early_stop_patience:
                print(f"Early stopping at epoch {epoch} (patience {args.early_stop_patience} reached)")
                break

    if os.path.exists(best_ckpt_path):
        checkpoint = torch.load(best_ckpt_path, map_location=device)
        model.load_state_dict(checkpoint["model"])
        print(
            f"\nLoaded best checkpoint from epoch {checkpoint.get('epoch', best_epoch)} "
            f"with val_loss={checkpoint.get('val_loss', float('nan')):.4f}, "
            f"val_acc={checkpoint.get('val_acc', float('nan')):.4f}, "
            f"val_f1={checkpoint.get('val_f1', float('nan')):.4f}, "
            f"val_f1_macro={checkpoint.get('val_f1_macro', float('nan')):.4f}, "
            f"val_brec={checkpoint.get('val_balanced_recall', float('nan')):.4f}"
        )
    else:
        print("\nWarning: best checkpoint not found; evaluating the last-epoch model.")

    test_metrics = run_epoch(
        model, test_loader, criterion, optimizer, device, model_type, train=False, use_amp=use_amp, scaler=None
    )
    print(f"\nTest | loss {test_metrics['loss']:.4f} acc {test_metrics['acc']:.4f} f1 {test_metrics['f1']:.4f}")
    print(f"Confusion Matrix:\n{test_metrics['confusion_matrix']}")
    cm = test_metrics["confusion_matrix"]
    recalls = cm.diagonal() / np.clip(cm.sum(axis=1), a_min=1, a_max=None)
    print(
        "Per-class recall | "
        f"neutral={recalls[0]:.4f} happy={recalls[1]:.4f} fear={recalls[2]:.4f}"
    )


if __name__ == "__main__":
    main()
