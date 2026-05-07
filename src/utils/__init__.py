"""Utility helpers for the EEG-RSA pipeline.

"""
from .paths import get_paths, Paths
from .stats import (
    upper_tri,
    spearman,
    partial_spearman,
    loo_upper,
    bootstrap_ci,
    sign_flip_perm,
    slice_emotion,
)
from .io import load_eeg_rdms

__all__ = [
    "get_paths",
    "Paths",
    "upper_tri",
    "spearman",
    "partial_spearman",
    "loo_upper",
    "bootstrap_ci",
    "sign_flip_perm",
    "slice_emotion",
    "load_eeg_rdms",
]
