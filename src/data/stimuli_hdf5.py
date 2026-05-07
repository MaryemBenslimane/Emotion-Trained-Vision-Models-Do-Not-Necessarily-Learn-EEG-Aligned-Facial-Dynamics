"""HDF5 stimulus loader for the 18-stimulus FER paradigm.

Each ``Slide{N}.h5`` file stores one temporal frame for all 18 stimuli:
    dataset ``images``: shape ``(18, 224, 224, 3)``, dtype ``uint8``.

There are 15 such files (Slide1 … Slide15), corresponding to 15 uniformly
sampled temporal frames of the stimulus videos.

Usage
-----
::

    from src.data.stimuli_hdf5 import load_all_slides, build_pixel_rdm
    stim = load_all_slides("data/hdf5")             # (18, 15, 3, 224, 224)
    rdm  = build_pixel_rdm("data/hdf5")             # (18, 18) float32
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import h5py
import numpy as np
import torch
from torchvision import transforms


# Default normalisation matching the trained model pipeline
DEFAULT_TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def load_slide_images(
    hdf5_dir: Path | str,
    slide_idx: int,
    n_stimuli: int = 18,
    transform: Optional[transforms.Compose] = None,
) -> torch.Tensor:
    """Load the ``(n_stimuli, 3, 224, 224)`` tensor for one slide.

    Parameters
    ----------
    hdf5_dir:
        Directory containing ``Slide{1..15}.h5`` files.
    slide_idx:
        1-based slide index (1 … 15).
    n_stimuli:
        Number of stimuli to load from each HDF5 file (default 18).
    transform:
        Torchvision transform applied to each image.  Defaults to
        ``ToTensor + ImageNet normalisation``.

    Returns
    -------
    torch.Tensor
        Shape ``(n_stimuli, 3, H, W)``.
    """
    hdf5_dir = Path(hdf5_dir)
    path = hdf5_dir / f"Slide{slide_idx}.h5"
    if not path.exists():
        raise FileNotFoundError(path)

    if transform is None:
        transform = DEFAULT_TRANSFORM

    with h5py.File(path, "r") as fh:
        imgs = fh["images"][:n_stimuli]  # (n_stimuli, 224, 224, 3) uint8

    tensors = torch.stack([transform(img) for img in imgs])
    return tensors


def load_all_slides(
    hdf5_dir: Path | str,
    n_slides: int = 15,
    n_stimuli: int = 18,
    transform: Optional[transforms.Compose] = None,
) -> torch.Tensor:
    """Load all slides into a ``(n_stimuli, n_slides, 3, H, W)`` tensor.

    Parameters
    ----------
    hdf5_dir:
        Directory containing ``Slide{1..N}.h5`` files.
    n_slides:
        Number of slides to load.
    n_stimuli:
        Number of stimuli per slide.
    transform:
        Per-image transform.

    Returns
    -------
    torch.Tensor
        Shape ``(n_stimuli, n_slides, 3, H, W)``.
    """
    slide_tensors = []
    for s in range(1, n_slides + 1):
        slide_tensors.append(
            load_slide_images(hdf5_dir, s, n_stimuli=n_stimuli, transform=transform)
        )
    # (n_slides, n_stimuli, C, H, W) -> (n_stimuli, n_slides, C, H, W)
    return torch.stack(slide_tensors, dim=1)


def build_pixel_rdm(
    hdf5_dir: Path | str,
    n_slides: int = 15,
    n_stimuli: int = 18,
) -> np.ndarray:
    """Build an 18x18 pixel-level RDM (correlation distance).

    For each stimulus, mean-pool pixel values across the *n_slides* temporal
    frames.  Then compute pairwise correlation distance.

    Returns
    -------
    np.ndarray
        Shape ``(18, 18)``, dtype ``float32``.
    """
    hdf5_dir = Path(hdf5_dir)
    pooled = np.zeros((n_stimuli, 224 * 224 * 3), dtype=np.float64)
    for s in range(1, n_slides + 1):
        with h5py.File(hdf5_dir / f"Slide{s}.h5", "r") as fh:
            imgs = fh["images"][:n_stimuli].astype(np.float64)  # (18, 224, 224, 3)
        pooled += imgs.reshape(n_stimuli, -1)
    pooled /= n_slides

    a = pooled - pooled.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(a, axis=1, keepdims=True)
    z = a / np.clip(norms, 1e-12, None)
    rdm = 1.0 - z @ z.T
    np.fill_diagonal(rdm, 0.0)
    return rdm.astype(np.float32)
