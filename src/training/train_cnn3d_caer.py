"""Train the CNN-3D or CNN-2D (ResNet18 + GRU) model on the CAER dataset.

Model selection is via --model flag (cnn3d or cnn2d).

Usage::

    python train_cnn3d_caer.py \\
        --data /path/to/caer \\
        --model cnn3d \\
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
    """Run one epoch; return loss/accuracy/F1/balanced-recall + confusion matrix.

    See ``train_cnn2d_caer.run_epoch`` for the same semantics.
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
    """Parse CLI args, train CNN-3D / CNN-2D with early stopping, evaluate on test."""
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
    parser.add_argument("--caer_temporal_jitter", action="store_true")
    parser.add_argument("--caer_augment", action="store_true")
    parser.add_argument("--caer_center_crop_ratio", type=float, default=1.0)
    parser.add_argument("--caer_face_crop", action="store_true")
    parser.add_argument("--caer_face_expand", type=float, default=1.3)
    parser.add_argument("--caer_face_detect_interval", type=int, default=4)
    parser.add_argument("--caer_color_jitter", type=float, default=0.2)
    parser.add_argument("--caer_blur_prob", type=float, default=0.15)
    parser.add_argument("--caer_noise_std", type=float, default=0.02)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--weighted_sampler", action="store_true")
    parser.add_argument("--class_weight", action="store_true")
    parser.add_argument("--focal_gamma", type=float, default=0.0)
    parser.add_argument(
        "--monitor",
        default="val_macro_f1",
        choices=["val_loss", "val_macro_f1", "val_balanced_recall"],
    )
    parser.add_argument("--early_stop_patience", type=int, default=10)
    parser.add_argument("--min_train_samples_per_class", type=int, default=5)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    train_ds = CAERVideoDataset(args.data, split="train", hflip_prob=args.hflip,
                                temporal_stride=args.temporal_stride, clip_len=args.clip_len, seed=args.seed,
                                temporal_jitter=args.caer_temporal_jitter, augment=args.caer_augment,
                                center_crop_ratio=args.caer_center_crop_ratio, face_crop=args.caer_face_crop,
                                face_expand=args.caer_face_expand, face_detect_interval=args.caer_face_detect_interval,
                                color_jitter=args.caer_color_jitter, blur_prob=args.caer_blur_prob, noise_std=args.caer_noise_std)
    val_ds = CAERVideoDataset(args.data, split="validation", hflip_prob=0.0,
                              temporal_stride=args.temporal_stride, clip_len=args.clip_len, seed=args.seed,
                              temporal_jitter=False, augment=False,
                              center_crop_ratio=args.caer_center_crop_ratio, face_crop=args.caer_face_crop,
                              face_expand=args.caer_face_expand, face_detect_interval=args.caer_face_detect_interval,
                              color_jitter=0.0, blur_prob=0.0, noise_std=0.0)
    test_ds = CAERVideoDataset(args.data, split="test", hflip_prob=0.0,
                               temporal_stride=args.temporal_stride, clip_len=args.clip_len, seed=args.seed,
                               temporal_jitter=False, augment=False,
                               center_crop_ratio=args.caer_center_crop_ratio, face_crop=args.caer_face_crop,
                               face_expand=args.caer_face_expand, face_detect_interval=args.caer_face_detect_interval,
                               color_jitter=0.0, blur_prob=0.0, noise_std=0.0)
    train_counts = Counter(label for _, label in train_ds.samples)
    print(f"Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")
    print(f"Class counts (train): {dict(train_counts)}")

    if args.model == "cnn3d":
        model = Small3DCNN(num_classes=3)
        model_type = "cnn3d"
    else:
        model = ResNet2DTemporal(num_classes=3, temporal=args.temporal)
        model_type = "cnn2d"

    device = (torch.device("cuda") if args.device == "cuda" else
              torch.device("cpu") if args.device == "cpu" else
              torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")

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
        sampler = WeightedRandomSampler(torch.tensor(sample_weights, dtype=torch.double),
                                        len(sample_weights), replacement=True)
        shuffle_train = False

    loader_kw = dict(batch_size=args.batch, num_workers=max(0, args.num_workers),
                     pin_memory=device.type == "cuda", persistent_workers=args.num_workers > 0)
    train_loader = DataLoader(train_ds, shuffle=shuffle_train, sampler=sampler, **loader_kw)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kw)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_kw)

    class_weights = None
    if args.class_weight or args.focal_gamma > 0:
        counts = torch.zeros(3, dtype=torch.long)
        for lbl in train_labels:
            counts[lbl] += 1
        weights = (counts.sum() / counts.clamp(min=1)).to(torch.float32)
        weights = weights / weights.sum() * 3.0
        if args.class_weight:
            class_weights = weights.to(device)

    if args.focal_gamma > 0:
        criterion = FocalCrossEntropy(gamma=args.focal_gamma, class_weights=class_weights)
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
        train_metrics = run_epoch(model, train_loader, criterion, optimizer, device, model_type,
                                  train=True, use_amp=use_amp, scaler=scaler)
        val_metrics = run_epoch(model, val_loader, criterion, optimizer, device, model_type,
                                train=False, use_amp=use_amp, scaler=None)
        print(f"Epoch {epoch:02d} | train loss {train_metrics['loss']:.4f} acc {train_metrics['acc']:.4f} "
              f"f1m {train_metrics['f1_macro']:.4f} | val loss {val_metrics['loss']:.4f} "
              f"acc {val_metrics['acc']:.4f} f1m {val_metrics['f1_macro']:.4f}")

        if args.monitor == "val_loss":
            improved = val_metrics["loss"] < best_val_loss
            monitor_value = -val_metrics["loss"]
        elif args.monitor == "val_balanced_recall":
            improved = val_metrics["balanced_recall"] > best_monitor
            monitor_value = val_metrics["balanced_recall"]
        else:
            improved = val_metrics["f1_macro"] > best_monitor
            monitor_value = val_metrics["f1_macro"]

        if improved:
            best_val_loss = min(best_val_loss, val_metrics["loss"])
            best_monitor = max(best_monitor, monitor_value)
            patience_counter = 0
            best_epoch = epoch
            torch.save({"model": model.state_dict(), "epoch": epoch, "args": vars(args)}, best_ckpt_path)
            print(f"  -> Saved best checkpoint (epoch={epoch})")
        else:
            patience_counter += 1
            if patience_counter >= args.early_stop_patience:
                print(f"Early stopping at epoch {epoch}")
                break

    if os.path.exists(best_ckpt_path):
        model.load_state_dict(torch.load(best_ckpt_path, map_location=device)["model"])
    test_metrics = run_epoch(model, test_loader, criterion, optimizer, device, model_type,
                             train=False, use_amp=use_amp, scaler=None)
    print(f"\nTest | loss {test_metrics['loss']:.4f} acc {test_metrics['acc']:.4f} f1 {test_metrics['f1']:.4f}")
    print(f"Confusion Matrix:\n{test_metrics['confusion_matrix']}")


if __name__ == "__main__":
    main()
