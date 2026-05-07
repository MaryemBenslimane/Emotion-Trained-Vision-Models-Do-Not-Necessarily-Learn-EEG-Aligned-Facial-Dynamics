"""RDM utility functions.
"""
from __future__ import annotations

import numpy as np


def correlation_rdm(activations: np.ndarray) -> np.ndarray:
    """Compute a correlation-distance RDM from an activation matrix.

    Parameters
    ----------
    activations:
        Array of shape ``(N, D)`` where *N* is the number of stimuli and *D*
        the feature dimension.

    Returns
    -------
    np.ndarray
        Symmetric ``(N, N)`` RDM with zeros on the diagonal and values in
        ``[0, 2]`` (correlation distance = 1 - Pearson r).
    """
    if activations.ndim != 2 or activations.shape[0] == 0:
        raise ValueError(
            f"Expected (N, D) activation matrix, got {activations.shape}"
        )
    a = activations.astype(np.float64)
    a = a - a.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(a, axis=1, keepdims=True)
    # Replace near-zero norms with 1 to avoid division by zero (constant rows
    # will have zero correlation with everything → distance = 1 off-diagonal)
    norms = np.where(norms < 1e-12, 1.0, norms)
    z = a / norms
    rdm = 1.0 - z @ z.T
    np.fill_diagonal(rdm, 0.0)
    return np.clip(rdm, 0.0, 2.0).astype(np.float32)
