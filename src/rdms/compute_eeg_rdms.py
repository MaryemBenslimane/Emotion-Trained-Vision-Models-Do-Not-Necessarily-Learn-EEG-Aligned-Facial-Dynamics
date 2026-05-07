"""Compute per-subject EEG RDMs from averaged over trials EEG pickle files.

Input:  directory of ``<subject>_avg.pkl`` files, each a dict mapping
        ROI name → np.ndarray of shape (n_stimulus, n_channels, n_timepoints).
Output: per-subject ``.npy`` files of shape
        (n_rois, n_timepoints, n_stimulus, n_stimulus).

Usage::

    python -m src.rdms.compute_eeg_rdms \\
        --input_dir data/eeg/avg_pkl \\
        --out_dir   data/eeg/windowed_rdms \\
        --metric    correlation
"""
from __future__ import annotations

import argparse
import glob
import os
import pickle
from typing import Dict, List

import numpy as np


def pairwise_distance(x: np.ndarray, metric: str) -> np.ndarray:
    """Symmetric ``(n, n)`` pairwise-distance matrix between rows of ``x``.

    ``metric`` is one of ``correlation`` (1 − Pearson r), ``cosine``
    (1 − cosine similarity) or ``euclidean``.  Diagonal entries are 0.
    """
    n = x.shape[0]
    out = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        xi = x[i]
        for j in range(i + 1, n):
            xj = x[j]
            if metric == "euclidean":
                d = float(np.linalg.norm(xi - xj))
            elif metric == "cosine":
                denom = float(np.linalg.norm(xi) * np.linalg.norm(xj))
                d = 1.0 if denom == 0 else 1.0 - float(np.dot(xi, xj) / denom)
            else:  # correlation
                xi0 = xi - xi.mean()
                xj0 = xj - xj.mean()
                denom = float(np.linalg.norm(xi0) * np.linalg.norm(xj0))
                d = 1.0 if denom == 0 else 1.0 - float(np.dot(xi0, xj0) / denom)
            out[i, j] = d
            out[j, i] = d
    return out


def compute_subject_rdms(subject_data: Dict[str, np.ndarray], metric: str) -> np.ndarray:
    """Build a ``(n_rois, n_timepoints, n_stim, n_stim)`` RDM tensor for one subject.

    Each ROI's array is expected to be ``(n_stim, n_channels, n_timepoints)``.
    For every ROI and every timepoint we compute the pairwise stimulus
    distance over the channel axis.
    """
    rois: List[str] = sorted(subject_data.keys())
    sample = np.asarray(subject_data[rois[0]], dtype=np.float32)
    if sample.ndim != 3:
        raise ValueError(
            f"Expected ROI arrays with shape (n_stimulus, n_channels, n_timepoints), "
            f"got {sample.shape}"
        )

    n_stimulus = sample.shape[0]
    n_timepoints = sample.shape[2]
    n_rois = len(rois)
    rdms = np.zeros((n_rois, n_timepoints, n_stimulus, n_stimulus), dtype=np.float32)

    for ri, roi in enumerate(rois):
        arr = np.asarray(subject_data[roi], dtype=np.float32)
        if arr.shape[0] != n_stimulus or arr.shape[2] != n_timepoints:
            raise ValueError(f"Inconsistent ROI shape for {roi}: {arr.shape}")
        for t in range(n_timepoints):
            rdms[ri, t] = pairwise_distance(arr[:, :, t], metric=metric)

    return rdms


def main() -> None:
    """CLI entry: iterate ``*_avg.pkl`` files and write per-subject windowed RDMs."""
    parser = argparse.ArgumentParser(description="Compute EEG RDMs from *_avg.pkl files.")
    parser.add_argument("--input_dir", required=True,
                        help="Directory containing *_avg.pkl files")
    parser.add_argument("--out_dir", required=True,
                        help="Directory to save output .npy RDMs")
    parser.add_argument("--metric",
                        choices=["correlation", "cosine", "euclidean"],
                        default="correlation")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    pkl_files = sorted(glob.glob(os.path.join(args.input_dir, "*_avg.pkl")))
    if not pkl_files:
        raise ValueError(f"No *_avg.pkl files found in {args.input_dir}")

    for pkl_path in pkl_files:
        with open(pkl_path, "rb") as f:
            data = pickle.load(f)
        if not isinstance(data, dict):
            raise ValueError(f"Expected dict in {pkl_path}, got {type(data)}")

        rdms = compute_subject_rdms(data, metric=args.metric)
        subject = os.path.basename(pkl_path).replace("_avg.pkl", "")
        out_path = os.path.join(args.out_dir, f"{subject}_windowed_rdms.npy")
        np.save(out_path, rdms)
        print(f"{subject}: saved {out_path}  shape={rdms.shape}")


if __name__ == "__main__":
    main()
