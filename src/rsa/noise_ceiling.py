"""Noise-ceiling re-export shim.

Exposes the LOO upper noise ceiling helper used consistently across all
analysis scripts.  The canonical formula is:

    1. Rank each subject's upper-triangle RDM vector.
    2. Compute the mean-of-ranks across subjects.
    3. For each subject, compute Spearman(subject_ranks, mean_of_ranks).
    4. Return the mean over subjects.

This is the *pipeline-style* upper ceiling (rank then mean-rank correlate),
which matches ``src.rsa.rsa_pipeline.compute_loo_noise_ceiling``.

Usage
-----
::

    from src.rsa.noise_ceiling import loo_upper
    nc_u = loo_upper(subj_upper_tri_vecs)   # (n_subj, n_pairs) → float
"""
from __future__ import annotations

import numpy as np

from src.utils.stats import loo_upper

__all__ = ["loo_upper"]
