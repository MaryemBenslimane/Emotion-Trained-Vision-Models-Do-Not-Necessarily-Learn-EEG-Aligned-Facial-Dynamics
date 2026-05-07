"""Compute VLM activation RDMs from per-condition activation files.

Expected input layout (produced by qwen_vl_model.py):
    activations/{condition_id}.pkl   -- dict {f"layer_{i}": (n_frames, hidden_size)}

Output:
    vlm_activation_rdms_{metric}.npy  -- (n_conditions, n_conditions, n_frames, n_layers)
    vlm_activation_rdms_{metric}.json -- metadata

Usage::

    python compute_vlm_rdms.py \\
        --activations_dir results/activations/vlm \\
        --frame_csv results/activations/vlm/frame_predictions.csv \\
        --output_dir results/model_rdms/vlm
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


def ensure_dir(path: str | Path) -> Path:
    """Create *path* if needed; return it as a ``Path``."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def pairwise_cosine_distance(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """``(N, N)`` cosine-distance matrix from a ``(N, D)`` matrix."""
    x = x.astype(np.float32)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    x = x / np.clip(norms, eps, None)
    sim = x @ x.T
    sim = np.clip(sim, -1.0, 1.0)
    return 1.0 - sim


def pairwise_correlation_distance(x: np.ndarray) -> np.ndarray:
    """``(N, N)`` correlation-distance matrix from a ``(N, D)`` matrix."""
    corr = np.corrcoef(x)
    corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)
    return 1.0 - corr


def _load_pkl_as_array(path: Path) -> np.ndarray:
    """Load .pkl produced by qwen_vl_model.py and return (n_frames, n_layers, hidden_size)."""
    with open(path, "rb") as f:
        data = pickle.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected dict in {path}, got {type(data)}")
    layer_keys = sorted(data.keys())
    layer_arrays = [np.asarray(data[k], dtype=np.float32) for k in layer_keys]
    # Each layer array is (n_frames, hidden_size); stack on axis=1 → (n_frames, n_layers, hidden_size)
    return np.stack(layer_arrays, axis=1)


def load_activation_stack(
    act_dir: Path,
    condition_order: List[str],
) -> Tuple[np.ndarray, int, int]:
    """Load per-condition .pkl files and stack them.

    Returns
    -------
    activations : (n_conditions, n_frames, n_layers, hidden_size)
    n_layers    : int
    n_frames    : int
    """
    arrays = []
    for cid in condition_order:
        path = act_dir / f"{cid}.pkl"
        if not path.exists():
            raise FileNotFoundError(f"Missing activation file: {path}")
        arrays.append(_load_pkl_as_array(path))

    # All conditions must have the same shape
    shapes = [a.shape for a in arrays]
    if len(set(shapes)) != 1:
        # Truncate to minimum frame count
        min_frames = min(s[0] for s in shapes)
        arrays = [a[:min_frames] for a in arrays]
        print(f"[WARN] Truncated to {min_frames} frames (shapes varied: {set(shapes)})")

    stacked = np.stack(arrays, axis=0)  # (n_cond, n_frames, n_layers, hidden)
    n_frames = stacked.shape[1]
    n_layers = stacked.shape[2]
    return stacked, n_layers, n_frames


def compute_rdms(activations: np.ndarray, metric: str) -> np.ndarray:
    """Compute pairwise RDMs per frame and layer.

    Parameters
    ----------
    activations : (n_conditions, n_frames, n_layers, hidden_size)
    metric      : "cosine" or "correlation"

    Returns
    -------
    rdms : (n_conditions, n_conditions, n_frames, n_layers)
    """
    n_conditions, n_frames, n_layers, _hidden = activations.shape
    rdms = np.zeros((n_conditions, n_conditions, n_frames, n_layers), dtype=np.float32)

    dist_fn = pairwise_correlation_distance if metric == "correlation" else pairwise_cosine_distance

    for fi in range(n_frames):
        for li in range(n_layers):
            x = activations[:, fi, li, :]  # (n_conditions, hidden)
            rdms[:, :, fi, li] = dist_fn(x)

    return rdms


def parse_args() -> argparse.Namespace:
    """CLI argument parser for :func:`main`."""
    p = argparse.ArgumentParser()
    p.add_argument(
        "--activations_dir",
        type=str,
        default="results/activations/vlm",
    )
    p.add_argument(
        "--frame_csv",
        type=str,
        default="results/activations/vlm/frame_predictions.csv",
    )
    p.add_argument(
        "--output_dir",
        type=str,
        default="results/model_rdms/vlm",
    )
    p.add_argument(
        "--metric",
        type=str,
        default="correlation",
        choices=["cosine", "correlation"],
    )
    return p.parse_args()


def main() -> None:
    """Stack per-condition VLM activations and dump a 4-D RDM tensor + metadata."""
    args = parse_args()
    out_dir = ensure_dir(args.output_dir)
    act_dir = Path(args.activations_dir)

    # Derive condition order from the frame CSV
    df = pd.read_csv(args.frame_csv)
    condition_order = sorted(df["condition_id"].unique().tolist())
    print(f"Conditions ({len(condition_order)}): {condition_order}")

    activations, n_layers, n_frames = load_activation_stack(act_dir, condition_order)
    print(f"Activation stack shape: {activations.shape}")

    rdms = compute_rdms(activations, metric=args.metric)

    out_path = out_dir / f"vlm_activation_rdms_{args.metric}.npy"
    np.save(out_path, rdms)

    metadata = {
        "condition_order": condition_order,
        "metric": args.metric,
        "rdm_shape": list(rdms.shape),
        "n_conditions": len(condition_order),
        "n_frames": n_frames,
        "n_layers": n_layers,
    }
    meta_path = out_dir / f"vlm_activation_rdms_{args.metric}.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Saved {out_path}")
    print(f"RDM shape: {rdms.shape}")


if __name__ == "__main__":
    main()
