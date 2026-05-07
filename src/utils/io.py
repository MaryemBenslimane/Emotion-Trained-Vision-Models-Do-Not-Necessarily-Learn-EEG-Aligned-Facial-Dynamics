"""I/O helpers for the EEG-RSA pipeline.

Currently exposes :func:`load_eeg_rdms` for loading per-subject windowed
EEG RDMs (with optional ROI averaging) and re-exports :func:`upper_tri`
from ``stats`` so analysis scripts have a single I/O entry point.

Usage
-----
::

    from src.utils.io import load_eeg_rdms
    eeg_stack, subjects = load_eeg_rdms("data/eeg/windowed_rdms")
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

# Re-export for convenience
from .stats import upper_tri  # noqa: F401


def load_eeg_rdms(
    eeg_rdm_dir: Path | str,
    suffix: str = "_windowed_rdms.npy",
    skip_prefix: str = "group_average",
    average_rois: bool = True,
) -> tuple[np.ndarray, list[str]]:
    """Load per-subject windowed EEG RDMs from *eeg_rdm_dir*.

    Each ``.npy`` file should contain either:

    * Shape ``(n_rois, n_windows, 18, 18)`` — ROI-specific; averaged over ROIs
      when *average_rois* is ``True``.
    * Shape ``(n_windows, 18, 18)`` — already ROI-averaged.

    Files whose stem starts with *skip_prefix* are ignored (e.g. group
    average files).

    Parameters
    ----------
    eeg_rdm_dir:
        Directory containing per-subject ``.npy`` RDM files.
    suffix:
        Filename suffix used to glob for subject files.
    skip_prefix:
        Stem prefix to exclude from loading.
    average_rois:
        When ``True`` and the loaded array is 4-D ``(n_rois, W, N, N)``,
        average over the ROI axis to produce ``(W, N, N)``.

    Returns
    -------
    (stack, subject_ids)
        * ``stack``: ``np.ndarray`` of shape ``(n_subjects, n_windows, 18, 18)``
        * ``subject_ids``: list of subject ID strings (derived from filenames)
    """
    eeg_rdm_dir = Path(eeg_rdm_dir)
    files = sorted(
        p for p in eeg_rdm_dir.glob(f"*{suffix}")
        if not p.stem.startswith(skip_prefix)
    )
    if len(files) < 3:
        raise FileNotFoundError(
            f"Need at least 3 subject RDM files in {eeg_rdm_dir}, found {len(files)}"
        )

    arrays: list[np.ndarray] = []
    subject_ids: list[str] = []
    expected_shape: tuple | None = None

    for p in files:
        a = np.load(p)
        # Optionally average over ROI axis
        if a.ndim == 4 and average_rois:
            a = a.mean(axis=0)  # (n_rois, W, N, N) -> (W, N, N)
        if a.ndim != 3 or a.shape[1] != a.shape[2]:
            raise ValueError(f"Unexpected RDM shape in {p.name}: {a.shape}")
        if expected_shape is None:
            expected_shape = a.shape
        elif a.shape != expected_shape:
            raise ValueError(
                f"Shape mismatch: {p.name} {a.shape} vs expected {expected_shape}"
            )
        arrays.append(a.astype(np.float32, copy=False))
        # Strip the suffix from the stem to get a subject identifier
        stem = p.stem
        if stem.endswith(suffix.removesuffix(".npy")):
            stem = stem[: -len(suffix.removesuffix(".npy"))]
        subject_ids.append(stem)

    return np.stack(arrays, axis=0), subject_ids
