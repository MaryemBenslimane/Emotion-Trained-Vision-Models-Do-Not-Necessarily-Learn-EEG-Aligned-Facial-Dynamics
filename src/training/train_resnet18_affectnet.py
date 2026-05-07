"""Train ResNet-18 on AffectNet for facial emotion recognition.

Usage::

    python train_resnet18_affectnet.py \\
        --dataset /path/to/AffectNet/hdf5 \\
        --model resnet18 \\
        --num_classes 3 \\
        --num_epochs 30 \\
        --batch_size 64 \\
        --seed 42
"""

import os
import time
import random
import logging

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models
from tqdm import tqdm
from sklearn.model_selection import ParameterGrid

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def train_one_epoch(model, loader, criterion, optimizer, device):
    """Train one epoch; return ``(mean_loss, mean_acc_pct)``."""
    model.train()
    running_loss = 0.0
    n_correct = 0
    n_total = 0
    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * inputs.size(0)
        n_correct += (outputs.argmax(1) == labels).sum().item()
        n_total += inputs.size(0)
    return running_loss / n_total, 100.0 * n_correct / n_total


def evaluate(model, loader, criterion, device):
    """Evaluate the model on a loader; return ``(mean_loss, mean_acc_pct)``."""
    model.eval()
    running_loss = 0.0
    n_correct = 0
    n_total = 0
    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * inputs.size(0)
            n_correct += (outputs.argmax(1) == labels).sum().item()
            n_total += inputs.size(0)
    return running_loss / n_total, 100.0 * n_correct / n_total


def build_resnet18(num_classes, pretrained=False):
    """Build a torchvision ResNet18 with a dropout + linear classification head."""
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    in_feats = model.fc.in_features
    model.fc = nn.Sequential(nn.Dropout(0.2), nn.Linear(in_feats, num_classes))
    return model


def run_training(args, params, dataset_loader, dataset_sizes, device):
    """Train one configuration of (lr, weight_decay, step_size, gamma).

    Returns ``(model_with_best_weights, best_val_accuracy)``.
    """
    model = build_resnet18(args.num_classes, pretrained=args.pretrained)
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=params["step_size"], gamma=params["gamma"]
    )

    best_acc = -1.0
    best_model_state = None
    for epoch in tqdm(range(args.num_epochs), desc="epochs"):
        train_loss, train_acc = train_one_epoch(
            model, dataset_loader["train"], criterion, optimizer, device
        )
        val_loss, val_acc = evaluate(
            model, dataset_loader["valid"], criterion, device
        )
        scheduler.step()
        logger.info(
            f"Epoch {epoch+1}/{args.num_epochs}  "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.2f}%  "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.2f}%"
        )
        if val_acc > best_acc:
            best_acc = val_acc
            best_model_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_model_state)
    return model, best_acc


def main():
    """CLI entry point: grid-search hyperparameters and save the best checkpoint."""
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True,
                        help="Path to AffectNet HDF5 directory")
    parser.add_argument("--model", type=str, default="resnet18",
                        choices=["resnet18"])
    parser.add_argument("--num_classes", type=int, default=3)
    parser.add_argument("--n_input_channels", type=int, default=3)
    parser.add_argument("--num_epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--pretrained", action="store_true",
                        help="Initialize from ImageNet weights")
    parser.add_argument("--out_weights", type=str, default="models/checkpoints/resnet18_affectnet.pth")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    # Import data utilities (expected to be provided separately)
    import sys
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
    from src.data.affectnet_dataset import dataloader

    dataset_loader, dataset_sizes = dataloader(
        args.batch_size, args.dataset, args.n_input_channels
    )

    param_grid = {
        "lr": [1e-3, 1e-4],
        "weight_decay": [1e-2, 1e-3],
        "step_size": [7, 10],
        "gamma": [0.1, 0.5],
    }

    best_params = None
    best_accuracy = 0.0

    for params in ParameterGrid(param_grid):
        logger.info(f"Trying params: {params}")
        _, acc = run_training(args, params, dataset_loader, dataset_sizes, device)
        logger.info(f"  val_acc={acc:.2f}%")
        if acc > best_accuracy:
            best_accuracy = acc
            best_params = params

    logger.info(f"Best params: {best_params}  best_acc={best_accuracy:.2f}%")

    model, _ = run_training(args, best_params, dataset_loader, dataset_sizes, device)

    # Test
    test_loss, test_acc = evaluate(model, dataset_loader["test"], nn.CrossEntropyLoss(), device)
    logger.info(f"Test accuracy: {test_acc:.2f}%  test_loss={test_loss:.4f}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out_weights)), exist_ok=True)
    torch.save(model.state_dict(), args.out_weights)
    logger.info(f"Saved weights: {args.out_weights}")


if __name__ == "__main__":
    main()
