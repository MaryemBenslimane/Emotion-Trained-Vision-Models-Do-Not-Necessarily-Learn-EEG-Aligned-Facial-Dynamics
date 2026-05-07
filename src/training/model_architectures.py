"""Model architecture definitions for the EEG-model RSA study.

Contains:
  - Small3DCNN  : compact 3-D CNN baseline for (C, T, H, W) video input.
  - ResNet2DTemporal : per-frame 2-D CNN + GRU / mean temporal pooling.

Both classes are used both for training (``src/training/train_*.py``) and for
loading checkpoints during activation extraction
(``src/activations/extract_cnn2d_cnn3d.py``); changes here must keep the same
forward signature in both places.
"""

from typing import Literal

import torch
import torch.nn as nn
import torchvision


class Small3DCNN(nn.Module):
    """Compact 3D CNN baseline for ``(B, C, T, H, W)`` video input.

    Stack of four ``Conv3d → BatchNorm3d → ReLU`` blocks with downsampling
    (spatial-only first, then spatio-temporal), an adaptive pool to
    ``(1, 1, 1)``, and a linear classifier head.  Used as the trained
    "CNN-3D (CAER)" model in the paper.
    """

    def __init__(self, num_classes: int = 3, in_channels: int = 3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv3d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2)),

            nn.Conv3d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2)),

            nn.Conv3d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm3d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2)),

            nn.Conv3d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm3d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool3d((1, 1, 1)),
        )
        self.classifier = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x: (B, C, T, H, W)`` → logits ``(B, num_classes)``."""
        x = self.features(x)
        x = x.flatten(1)
        return self.classifier(x)


class ResNet2DTemporal(nn.Module):
    """2D CNN per-frame backbone + temporal aggregator.

    Each frame is passed independently through a torchvision ResNet (18 or 34,
    randomly initialised — no ImageNet weights).  The resulting per-frame
    feature sequence is then aggregated either by taking the last hidden state
    of a single-layer GRU (``temporal="gru"``) or by mean-pooling over time
    (``temporal="mean"``).  A linear head produces the logits.
    """

    def __init__(
        self,
        num_classes: int = 3,
        backbone: Literal["resnet18", "resnet34"] = "resnet18",
        temporal: Literal["mean", "gru"] = "gru",
        hidden_size: int = 256,
    ):
        super().__init__()

        if backbone == "resnet34":
            base = torchvision.models.resnet34(weights=None)
        else:
            base = torchvision.models.resnet18(weights=None)

        self.feature_dim = base.fc.in_features
        base.fc = nn.Identity()
        self.backbone = base

        self.temporal = temporal
        if temporal == "gru":
            self.gru = nn.GRU(self.feature_dim, hidden_size, batch_first=True)
            self.classifier = nn.Linear(hidden_size, num_classes)
        else:
            self.gru = None
            self.classifier = nn.Linear(self.feature_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x: (B, T, C, H, W)`` → logits ``(B, num_classes)``.

        Internally folds the time axis into the batch for the per-frame CNN
        pass, then unfolds before the temporal aggregator.
        """
        b, t, c, h, w = x.shape
        x = x.view(b * t, c, h, w)
        feats = self.backbone(x)  # (B*T, D)
        feats = feats.view(b, t, -1)

        if self.temporal == "gru":
            out, _ = self.gru(feats)
            pooled = out[:, -1, :]
        else:
            pooled = feats.mean(dim=1)

        return self.classifier(pooled)
