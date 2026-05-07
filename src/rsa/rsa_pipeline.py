"""Canonical subject-level RSA + LOO noise-ceiling + group inference.

Design:
- Subject-level RSA: per-subject Spearman of model RDM vs subject RDM, then
  group-level inference on the resulting (n_subj,) values per cell.
- LOO noise ceiling: upper = corr(s_i, group_mean); lower = corr(s_i, mean(s_!=i)).
  Computed on the same per-subject RDMs that drive the RSA, so the bound is
  internally consistent.
- Per-emotion variant: same procedure, with both EEG and model RDMs sliced to
  the N stimuli of one emotion.
- No NC-ratio normalization. NC is reported alongside RSA as a reference range.
  See Nili et al. (2014) for why the ratio is unstable in low-NC regimes.

Shapes throughout
-----------------
- ``subject_rdms``: ``(n_subj, n_window, n_cond, n_cond)``  -- ROI-averaged
- ``model_rdms``:   ``(n_layer, n_modeltime, n_cond, n_cond)``
- ``subject_rsa``:  ``(n_subj, n_window, n_layer, n_modeltime)``
- ``group_rsa``:    ``(n_window, n_layer, n_modeltime)``  -- mean over subjects
- ``nc_upper``, ``nc_lower``: ``(n_window,)``

Usage
-----
::

    from src.rsa.rsa_pipeline import run_pipeline, load_subject_windowed_rdms
    subj, ids = load_subject_windowed_rdms("data/eeg/windowed_rdms")
    result   = run_pipeline(subj, model_rdms, ids, emotion="fear")
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, t as student_t
from scipy.stats import wilcoxon as _wilcoxon

# Emotion indices for slicing condition RDMs.
# 18 conditions = 6 actors x 3 emotions (fear, happy, neutral), interleaved.
EMOTION_INDICES = {
    "fear":    np.array([0, 3, 6, 9, 12, 15]),
    "happy":   np.array([1, 4, 7, 10, 13, 16]),
    "neutral": np.array([2, 5, 8, 11, 14, 17]),
}

EPS = 1e-12


def upper_triangle(rdm: np.ndarray) -> np.ndarray:
    """Return upper-triangle (k=1) entries from the last two axes."""
    n = rdm.shape[-1]
    if rdm.shape[-2] != n:
        raise ValueError(f"Expected square RDM in last two axes, got {rdm.shape}")
    iu, ju = np.triu_indices(n, k=1)
    return rdm[..., iu, ju]


def _rank_along_last(x: np.ndarray) -> np.ndarray:
    """Rank along the last axis, handling ties with average ranks."""
    return rankdata(x, axis=-1).astype(np.float64, copy=False)


def _spearman_dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Spearman correlation between rows of two equal-length last-axis arrays.

    Broadcasts: a (..., D), b (..., D) -> (...,).
    """
    if a.shape[-1] != b.shape[-1]:
        raise ValueError(f"Last-axis mismatch: a={a.shape}, b={b.shape}")
    ar = _rank_along_last(a)
    br = _rank_along_last(b)
    ar = ar - ar.mean(axis=-1, keepdims=True)
    br = br - br.mean(axis=-1, keepdims=True)
    a_norm = np.linalg.norm(ar, axis=-1)
    b_norm = np.linalg.norm(br, axis=-1)
    denom = np.clip(a_norm * b_norm, EPS, None)
    return np.sum(ar * br, axis=-1) / denom


def slice_emotion(rdm: np.ndarray, emotion: str | None) -> np.ndarray:
    """Slice the last two axes of an ``(..., 18, 18)`` RDM to a per-emotion sub-RDM.

    ``emotion=None`` returns the input unchanged; otherwise the appropriate
    6-stimulus index set from :data:`EMOTION_INDICES` is used to extract a
    ``(..., 6, 6)`` sub-matrix.
    """
    if emotion is None:
        return rdm
    idx = EMOTION_INDICES[emotion]
    return rdm[..., idx[:, None], idx[None, :]]


@dataclass
class RSAResult:
    """Container for the outputs of :func:`run_pipeline` (one model x emotion).

    All arrays preserve the ``window`` axis exactly so downstream callers can
    pick a peak coordinate and look up the noise ceiling at the same window.
    """

    subject_rsa: np.ndarray       # (n_subj, n_window, n_layer, n_modeltime)
    group_mean: np.ndarray        # (n_window, n_layer, n_modeltime)
    group_sem: np.ndarray         # (n_window, n_layer, n_modeltime)
    nc_upper: np.ndarray          # (n_window,)
    nc_lower: np.ndarray          # (n_window,)
    subjects: list[str]
    emotion: str | None
    n_conditions: int


def compute_subject_rsa(
    subject_rdms: np.ndarray,
    model_rdms: np.ndarray,
) -> np.ndarray:
    """Per-subject Spearman RSA between subject windowed RDMs and model RDMs.

    subject_rdms: (n_subj, n_window, n_cond, n_cond)
    model_rdms:   (n_layer, n_modeltime, n_cond, n_cond)
    returns: (n_subj, n_window, n_layer, n_modeltime)
    """
    if subject_rdms.shape[-1] != model_rdms.shape[-1]:
        raise ValueError(
            f"Condition mismatch: subjects {subject_rdms.shape[-2:]} vs model {model_rdms.shape[-2:]}"
        )
    s_vec = upper_triangle(subject_rdms)        # (n_subj, n_window, P)
    m_vec = upper_triangle(model_rdms)          # (n_layer, n_modeltime, P)

    # Pre-rank once; broadcast for pairwise Spearman.
    s_rank = _rank_along_last(s_vec)
    m_rank = _rank_along_last(m_vec)
    s_centered = s_rank - s_rank.mean(axis=-1, keepdims=True)
    m_centered = m_rank - m_rank.mean(axis=-1, keepdims=True)
    s_norm = np.linalg.norm(s_centered, axis=-1, keepdims=True)
    m_norm = np.linalg.norm(m_centered, axis=-1, keepdims=True)
    s_z = np.divide(s_centered, np.clip(s_norm, EPS, None), where=s_norm > EPS,
                    out=np.zeros_like(s_centered))
    m_z = np.divide(m_centered, np.clip(m_norm, EPS, None), where=m_norm > EPS,
                    out=np.zeros_like(m_centered))

    # einsum: subj, win, P  *  layer, time, P  ->  subj, win, layer, time
    return np.einsum("swp,ltp->swlt", s_z, m_z, optimize=True).astype(np.float32)


def compute_loo_noise_ceiling(subject_rdms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Leave-one-out upper/lower noise ceilings, per window.

    subject_rdms: (n_subj, n_window, n_cond, n_cond)
    returns (upper, lower), each shape (n_window,).

    upper = mean_i corr(s_i, mean_j s_j)            # group mean includes self
    lower = mean_i corr(s_i, mean_{j!=i} s_j)       # leave-self-out
    """
    s_vec = upper_triangle(subject_rdms).astype(np.float64)   # (subj, win, P)
    n_subj = s_vec.shape[0]
    if n_subj < 3:
        raise ValueError(f"Need at least 3 subjects, got {n_subj}")

    s_rank = _rank_along_last(s_vec)
    sum_rank = s_rank.sum(axis=0)                              # (win, P)
    grp_rank = sum_rank / n_subj                               # (win, P) — mean of ranks

    # Spearman corr between subject ranks and group-mean ranks.
    upper = _spearman_corr_pre_ranked(s_rank, grp_rank).mean(axis=0)
    # LOO: per-subject, exclude self from the group.
    loo_grp_rank = (sum_rank[None, :, :] - s_rank) / (n_subj - 1)  # (subj, win, P)
    lower = _spearman_corr_pre_ranked(s_rank, loo_grp_rank, paired=True).mean(axis=0)

    return upper.astype(np.float32), lower.astype(np.float32)


def _spearman_corr_pre_ranked(
    a_rank: np.ndarray,
    b_rank: np.ndarray,
    paired: bool = False,
) -> np.ndarray:
    """Spearman from already-ranked vectors.

    a_rank: (subj, win, P)
    b_rank: (win, P) when paired=False, broadcast across subjects
            (subj, win, P) when paired=True
    returns: (subj, win)
    """
    a_c = a_rank - a_rank.mean(axis=-1, keepdims=True)
    if paired:
        b_c = b_rank - b_rank.mean(axis=-1, keepdims=True)
    else:
        b_c = b_rank - b_rank.mean(axis=-1, keepdims=True)
        b_c = b_c[None, :, :]   # broadcast across subjects
    a_norm = np.linalg.norm(a_c, axis=-1)
    b_norm = np.linalg.norm(b_c, axis=-1)
    denom = np.clip(a_norm * b_norm, EPS, None)
    return np.sum(a_c * b_c, axis=-1) / denom


def group_inference(
    subject_rsa: np.ndarray,
    wilcoxon: bool = False,
) -> dict[str, np.ndarray]:
    """One-sample group test (RSA > 0) with subject as random effect.

    Vectorized over all cells. The Wilcoxon backup is gated by `wilcoxon`
    because its scipy implementation is per-cell and slow on large grids;
    enable only when robustness against non-normal subject distributions
    matters.
    """
    if subject_rsa.ndim < 2:
        raise ValueError(f"Expected (n_subj, ...) array, got {subject_rsa.shape}")
    n_subj = subject_rsa.shape[0]
    df = n_subj - 1
    mean = subject_rsa.mean(axis=0)
    sd = subject_rsa.std(axis=0, ddof=1)
    sem = sd / np.sqrt(n_subj)

    sd_safe = np.where(sd > 1e-12, sd, np.inf)
    t_vals = mean / (sd_safe / np.sqrt(n_subj))
    # one-sided greater
    p_t = student_t.sf(t_vals, df=df)

    out: dict[str, np.ndarray] = {
        "mean": mean.astype(np.float32),
        "sem": sem.astype(np.float32),
        "t": t_vals.astype(np.float32),
        "p_t": p_t.astype(np.float32),
    }
    if wilcoxon:
        flat = subject_rsa.reshape(n_subj, -1).astype(np.float64)
        p_w = np.ones(flat.shape[1])
        for j in range(flat.shape[1]):
            col = flat[:, j]
            if np.allclose(col, col[0]):
                continue
            try:
                _, p_w[j] = _wilcoxon(col, alternative="greater", zero_method="wilcox")
            except ValueError:
                p_w[j] = 1.0
        out["p_wilcoxon"] = p_w.reshape(subject_rsa.shape[1:]).astype(np.float32)
    return out


def fdr_bh(pvals: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """Benjamini-Hochberg FDR control over a flat array of p-values.

    Returns a boolean mask of rejections with the same shape as *pvals*.
    The ``alpha`` argument is the family-wise FDR target (default 0.05).
    """
    flat = pvals.ravel().astype(np.float64)
    m = flat.size
    order = np.argsort(flat)
    ranked = flat[order]
    thresholds = (np.arange(1, m + 1) / m) * alpha
    passing = ranked <= thresholds
    if not passing.any():
        return np.zeros_like(pvals, dtype=bool)
    k_max = np.max(np.where(passing)[0])
    cutoff = ranked[k_max]
    return (pvals <= cutoff)


def load_subject_windowed_rdms(
    eeg_dir: Path,
    suffix: str = "_windowed_rdms.npy",
    skip_prefix: str = "group_average",
) -> tuple[np.ndarray, list[str]]:
    """Load per-subject ROI-averaged windowed RDMs.

    Returns (stack, subject_ids) with stack shape (n_subj, n_window, 18, 18).
    """
    eeg_dir = Path(eeg_dir)
    files = sorted(
        p for p in eeg_dir.glob(f"*{suffix}")
        if not p.stem.startswith(skip_prefix)
    )
    if len(files) < 3:
        raise FileNotFoundError(f"Need >=3 subject RDMs in {eeg_dir}, found {len(files)}")
    arrays = []
    subjects = []
    expected = None
    for p in files:
        a = np.load(p)
        if a.ndim == 4:
            a = a.mean(axis=0)  # (n_roi, W, N, N) -> (W, N, N)
        if a.ndim != 3 or a.shape[1] != a.shape[2]:
            raise ValueError(f"Bad RDM shape in {p.name}: {a.shape}")
        if expected is None:
            expected = a.shape
        elif a.shape != expected:
            raise ValueError(f"Shape inconsistency: {p.name} {a.shape} vs {expected}")
        arrays.append(a.astype(np.float32, copy=False))
        subjects.append(p.stem.replace(suffix.removesuffix(".npy"), ""))
    return np.stack(arrays, axis=0), subjects


def run_pipeline(
    subject_rdms: np.ndarray,
    model_rdms: np.ndarray,
    subjects: list[str],
    emotion: str | None,
) -> RSAResult:
    """Slice → subject RSA → noise ceiling → group aggregation in one call.

    Returns an :class:`RSAResult` carrying the per-subject RSA tensor, the
    group-level mean and SEM (over subjects), and the LOO noise-ceiling
    bounds at every window.
    """
    s_eeg = slice_emotion(subject_rdms, emotion)
    s_model = slice_emotion(model_rdms, emotion)
    n_cond = s_eeg.shape[-1]
    subject_rsa = compute_subject_rsa(s_eeg, s_model)
    nc_upper, nc_lower = compute_loo_noise_ceiling(s_eeg)
    n_subj = subject_rsa.shape[0]
    group_mean = subject_rsa.mean(axis=0).astype(np.float32)
    group_sem = (subject_rsa.std(axis=0, ddof=1) / np.sqrt(n_subj)).astype(np.float32)
    return RSAResult(
        subject_rsa=subject_rsa,
        group_mean=group_mean,
        group_sem=group_sem,
        nc_upper=nc_upper,
        nc_lower=nc_lower,
        subjects=subjects,
        emotion=emotion,
        n_conditions=n_cond,
    )
