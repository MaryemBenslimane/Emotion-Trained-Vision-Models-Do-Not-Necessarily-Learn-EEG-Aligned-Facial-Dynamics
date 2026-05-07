"""Statistical helpers for the EEG-RSA pipeline.

All functions are pure (no I/O) and operate on numpy arrays.  They are
consolidated here so that every analysis script imports from a single source
of truth rather than re-implementing the same helpers inline.

Contents
--------
Vector helpers
    :func:`upper_tri`        upper-triangle (k=1) flatten of an RDM
    :func:`slice_emotion`    pick out the per-emotion 6x6 sub-RDM
Correlation helpers
    :func:`spearman`         Spearman rank correlation between two vectors
    :func:`partial_spearman` Spearman of x and y partialling out z
Noise ceiling
    :func:`loo_upper`        pipeline-style upper bound (rank then mean-rank)
Inference helpers
    :func:`bootstrap_ci`     percentile bootstrap CI on the mean
    :func:`sign_flip_perm`   two-sided sign-flip permutation p-value

Usage
-----
::

    from src.utils.stats import spearman, slice_emotion, upper_tri
    r = spearman(upper_tri(slice_emotion(model_rdm, "fear")),
                 upper_tri(slice_emotion(eeg_rdm,   "fear")))
"""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata

# Emotion-to-index mapping for the 18-stimulus paradigm.
# Stimuli are ordered (Actor_Fear, Actor_Happy, Actor_Neutral, ...) repeating
# for 6 actors, giving 18 stimuli total.  Indices are 0-based.
EMOTION_INDICES: dict[str, np.ndarray] = {
    "all":     np.arange(18, dtype=np.int64),
    "fear":    np.array([0, 3, 6, 9, 12, 15], dtype=np.int64),
    "happy":   np.array([1, 4, 7, 10, 13, 16], dtype=np.int64),
    "neutral": np.array([2, 5, 8, 11, 14, 17], dtype=np.int64),
}


# ---------------------------------------------------------------------------
# Vector helpers
# ---------------------------------------------------------------------------

def upper_tri(rdm: np.ndarray) -> np.ndarray:
    """Return the upper-triangle (k=1) entries from the last two axes.

    Parameters
    ----------
    rdm:
        Array of shape (..., N, N).

    Returns
    -------
    np.ndarray
        Array of shape (..., N*(N-1)/2).
    """
    n = rdm.shape[-1]
    if rdm.shape[-2] != n:
        raise ValueError(f"Expected square RDM in last two axes, got {rdm.shape}")
    iu = np.triu_indices(n, k=1)
    return rdm[..., iu[0], iu[1]]


def slice_emotion(rdm: np.ndarray, emotion: str) -> np.ndarray:
    """Slice the last two axes of an (..., 18, 18) RDM to a per-emotion sub-RDM.

    For ``"all"`` the full 18x18 matrix is returned unchanged.
    For ``"fear"``, ``"happy"``, ``"neutral"`` a 6x6 sub-matrix is returned.

    Parameters
    ----------
    rdm:
        Array of shape (..., 18, 18).
    emotion:
        One of ``"all"``, ``"fear"``, ``"happy"``, ``"neutral"``.

    Returns
    -------
    np.ndarray
        Array of shape (..., 6, 6) for per-emotion slices or (..., 18, 18)
        for ``"all"``.
    """
    if emotion == "all":
        return rdm
    if emotion not in EMOTION_INDICES:
        raise KeyError(f"Unknown emotion {emotion!r}; expected one of {list(EMOTION_INDICES)}")
    idx = EMOTION_INDICES[emotion]
    return rdm[..., idx[:, None], idx[None, :]]


# ---------------------------------------------------------------------------
# Correlation helpers
# ---------------------------------------------------------------------------

def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation between two 1-D vectors.

    Returns NaN when either vector is constant.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    rx = rankdata(x)
    ry = rankdata(y)
    if np.std(rx) == 0 or np.std(ry) == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """Partial Spearman correlation between *x* and *y* controlling for *z*.

    Uses the standard partial-correlation formula on rank-transformed variables:

        r_xy.z = (r_xy - r_xz * r_yz) / sqrt((1 - r_xz^2) * (1 - r_yz^2))

    Returns NaN if any vector is constant.
    """
    rx = rankdata(np.asarray(x, dtype=np.float64).ravel())
    ry = rankdata(np.asarray(y, dtype=np.float64).ravel())
    rz = rankdata(np.asarray(z, dtype=np.float64).ravel())
    if np.std(rx) == 0 or np.std(ry) == 0 or np.std(rz) == 0:
        return float("nan")
    r_xy = float(np.corrcoef(rx, ry)[0, 1])
    r_xz = float(np.corrcoef(rx, rz)[0, 1])
    r_yz = float(np.corrcoef(ry, rz)[0, 1])
    denom = np.sqrt(max(1e-12, (1.0 - r_xz**2) * (1.0 - r_yz**2)))
    return (r_xy - r_xz * r_yz) / denom


# ---------------------------------------------------------------------------
# Noise ceiling
# ---------------------------------------------------------------------------

def loo_upper(subj_vecs: np.ndarray) -> float:
    """Pipeline-style upper noise ceiling.

    Canonical formula: rank each subject's upper-triangle vector, compute the
    mean-of-ranks across subjects, then correlate each subject's ranks to the
    mean-of-ranks vector.  The upper bound is the mean over subjects.

    This matches the pipeline in ``src/rsa/rsa_pipeline.py`` exactly (rank then
    mean-rank correlate, *not* mean then rank).

    Parameters
    ----------
    subj_vecs:
        Array of shape ``(n_subjects, n_pairs)`` containing upper-triangle
        vectors for each subject.

    Returns
    -------
    float
        Estimated upper noise ceiling.
    """
    subj_vecs = np.asarray(subj_vecs, dtype=np.float64)
    s_rank = np.stack([rankdata(v) for v in subj_vecs], axis=0)   # (S, P)
    grp_rank = s_rank.mean(axis=0)                                  # (P,)
    s_c = s_rank - s_rank.mean(axis=-1, keepdims=True)
    g_c = grp_rank - grp_rank.mean()
    s_norm = np.linalg.norm(s_c, axis=-1)
    g_norm = float(np.linalg.norm(g_c))
    if g_norm < 1e-12:
        return 0.0
    return float(np.mean((s_c @ g_c) / (s_norm * g_norm + 1e-12)))


# ---------------------------------------------------------------------------
# Inference helpers
# ---------------------------------------------------------------------------

def bootstrap_ci(
    delta_vec: np.ndarray,
    n_boot: int = 10_000,
    rng: np.random.Generator | None = None,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Non-parametric bootstrap 95% CI on the mean of *delta_vec*.

    Parameters
    ----------
    delta_vec:
        1-D array of per-subject delta values (e.g. trained_r - random_r).
    n_boot:
        Number of bootstrap resamples.
    rng:
        NumPy Generator; created with seed 0 if ``None``.
    alpha:
        Two-tailed alpha level (default 0.05 gives 95% CI).

    Returns
    -------
    (ci_lo, ci_hi): tuple[float, float]
    """
    if rng is None:
        rng = np.random.default_rng(0)
    delta_vec = np.asarray(delta_vec, dtype=np.float64)
    n = len(delta_vec)
    boots = np.array([
        delta_vec[rng.integers(0, n, n)].mean()
        for _ in range(n_boot)
    ])
    ci_lo = float(np.percentile(boots, 100 * alpha / 2))
    ci_hi = float(np.percentile(boots, 100 * (1 - alpha / 2)))
    return ci_lo, ci_hi


def sign_flip_perm(
    delta_vec: np.ndarray,
    n_perm: int = 10_000,
    rng: np.random.Generator | None = None,
) -> float:
    """Two-sided sign-flip permutation p-value for H0: mean(delta) == 0.

    Under H0, the sign of each subject's contribution is arbitrary.  The
    null distribution is built by randomly flipping signs of the delta values.

    Parameters
    ----------
    delta_vec:
        1-D array of per-subject delta values.
    n_perm:
        Number of permutations.
    rng:
        NumPy Generator; created with seed 0 if ``None``.

    Returns
    -------
    float
        Two-sided p-value.
    """
    if rng is None:
        rng = np.random.default_rng(0)
    delta_vec = np.asarray(delta_vec, dtype=np.float64)
    n = len(delta_vec)
    obs_abs = abs(delta_vec.mean())
    null = np.empty(n_perm)
    for k in range(n_perm):
        signs = rng.choice([-1.0, 1.0], size=n)
        null[k] = (signs * delta_vec).mean()
    return float((np.abs(null) >= obs_abs).mean())
