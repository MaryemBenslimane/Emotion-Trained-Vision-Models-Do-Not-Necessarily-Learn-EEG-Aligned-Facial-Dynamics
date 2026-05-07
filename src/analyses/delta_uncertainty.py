"""Subject-level Delta uncertainty: bootstrap 95% CI + sign-flip permutation.

For each (model, emotion) cell with a random control:
  1. Read the trained model's argmax (ROI-averaged window, layer, modeltime)
     coordinate from normalized_summary.json.
  2. For each subject s:
       NRSA_trained(s) = spearman(model_trained_RDM[layer, mt],
                                  EEG_subject_RDM[window]) / NC_upper(window)
       NRSA_random(s)  = same with model_random
       Delta(s)        = NRSA_trained(s) - NRSA_random(s)
  3. Report:
       - mean Delta  (matches published Delta)
       - 95% bootstrap CI over subjects (10,000 resamples)
       - paired sign-flip permutation p-value (10,000 perms, two-sided)

Per-emotion analyses use the per-emotion 6x6 sub-RDM (15 pairs).
All models are evaluated at the trained model's all-stim or per-emotion argmax.
"""
from __future__ import annotations

import json
from pathlib import Path

import yaml
import numpy as np
from scipy.stats import rankdata

_CFG = yaml.safe_load(open(Path(__file__).resolve().parents[2] / "configs" / "paths.yaml"))
_P = {k: Path(v) for k, v in _CFG["paths"].items()}

EEG_DIR  = _P["eeg_rdm_dir"]
MODEL_DIR = _P["model_rdm_dir"]
SUMMARY  = _P["rsa_dir"] / "normalized_summary.json"
OUT      = _P["rsa_dir"] / "delta_uncertainty.json"

# (trained_tag, random_tag) pairs with feasible random control
PAIRS = [
    ("cnn2d_caer", "cnn2d_caer_random"),
    ("cnn3d_caer", "cnn3d_caer_random"),
    ("dinov2_temporal", "dinov2_temporal_random"),
    ("resnet18_affectnet", "resnet18_affectnet_random"),
    ("vggface_affectnet", "vggface_affectnet_random"),
]
EMOTIONS = ["all", "fear", "happy", "neutral"]

EMOTION_INDICES = {
    "all":     np.arange(18),
    "fear":    np.array([0, 3, 6, 9, 12, 15]),
    "happy":   np.array([1, 4, 7, 10, 13, 16]),
    "neutral": np.array([2, 5, 8, 11, 14, 17]),
}

N_BOOT = 10_000
N_PERM = 10_000
RNG = np.random.default_rng(seed=20260502)


def upper_tri(rdm: np.ndarray) -> np.ndarray:
    """Upper-triangle (k=1) flatten of the last two axes."""
    n = rdm.shape[-1]
    iu = np.triu_indices(n, k=1)
    return rdm[..., iu[0], iu[1]]


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation between two 1-D vectors."""
    rx = rankdata(x); ry = rankdata(y)
    if np.std(rx) == 0 or np.std(ry) == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def slice_emotion(rdm: np.ndarray, emo: str) -> np.ndarray:
    """Per-emotion 6x6 sub-matrix of an 18x18 RDM."""
    idx = EMOTION_INDICES[emo]
    return rdm[..., idx[:, None], idx[None, :]]


def loo_upper(subj_rdms: np.ndarray) -> float:
    """Upper noise ceiling across (n_subj, n_pairs) upper-tri vectors.

    Uses the canonical-pipeline convention: rank each subject vector first,
    take the mean of ranks across subjects, then correlate each subject's
    ranks to the mean-of-ranks. (NOT 'rank the mean of raw values'.)
    """
    s_rank = np.stack([rankdata(v) for v in subj_rdms], axis=0)  # (S, P)
    grp_rank = s_rank.mean(axis=0)
    s_c = s_rank - s_rank.mean(axis=-1, keepdims=True)
    g_c = grp_rank - grp_rank.mean()
    s_norm = np.linalg.norm(s_c, axis=-1)
    g_norm = float(np.linalg.norm(g_c))
    if g_norm < 1e-12:
        return 0.0
    return float(np.mean((s_c @ g_c) / (s_norm * g_norm + 1e-12)))


def main() -> None:
    """Bootstrap CI + sign-flip permutation p over per-subject NRSA deltas."""
    summary = json.load(open(SUMMARY))
    subj_files = sorted(p for p in EEG_DIR.glob("*_windowed_rdms.npy")
                        if not p.name.startswith("group_average"))
    _s = np.stack([np.load(p) for p in subj_files], axis=0)
    eeg_full = _s.mean(axis=1) if _s.ndim == 5 else _s  # (S, 317, 18, 18)
    n_subj = eeg_full.shape[0]
    print(f"Loaded {n_subj} subjects, EEG tensor {eeg_full.shape}")

    rows: list[dict] = []
    for trained_tag, random_tag in PAIRS:
        m_trained = np.load(MODEL_DIR / f"{trained_tag}.npy")  # (L, T, 18, 18)
        m_random  = np.load(MODEL_DIR / f"{random_tag}.npy")
        for emo in EMOTIONS:
            coord = summary["models"][trained_tag][emo]["coord"]
            win, layer, mt = coord
            published_nrsa = summary["models"][trained_tag][emo]["normalized_rsa"]
            published_random_nrsa = summary["models"][random_tag][emo]["normalized_rsa"]

            m_t_vec = upper_tri(slice_emotion(m_trained[layer, mt], emo))
            m_r_vec = upper_tri(slice_emotion(m_random[layer, mt], emo))
            eeg_w = slice_emotion(eeg_full[:, win, :, :], emo)  # (S, k, k)
            eeg_vecs = upper_tri(eeg_w)  # (S, n_pairs)

            raw_t = np.array([spearman(m_t_vec, eeg_vecs[s]) for s in range(n_subj)])
            raw_r = np.array([spearman(m_r_vec, eeg_vecs[s]) for s in range(n_subj)])

            nc_u = loo_upper(eeg_vecs)
            if nc_u <= 1e-6:
                rows.append({"trained": trained_tag, "emotion": emo,
                             "skipped": True, "nc_upper": nc_u})
                continue

            nrsa_t = raw_t / nc_u
            nrsa_r = raw_r / nc_u
            delta_per_subj = nrsa_t - nrsa_r
            mean_delta = float(delta_per_subj.mean())

            boots = np.array([
                delta_per_subj[RNG.integers(0, n_subj, n_subj)].mean()
                for _ in range(N_BOOT)
            ])
            ci_lo = float(np.percentile(boots, 2.5))
            ci_hi = float(np.percentile(boots, 97.5))

            obs_abs = abs(mean_delta)
            null = np.empty(N_PERM)
            for k in range(N_PERM):
                signs = RNG.choice([-1.0, 1.0], size=n_subj)
                null[k] = (signs * delta_per_subj).mean()
            p_two = float((np.abs(null) >= obs_abs).mean())

            rows.append({
                "trained": trained_tag,
                "emotion": emo,
                "argmax_coord": coord,
                "n_subjects": n_subj,
                "nc_upper": nc_u,
                "trained_NRSA_subjmean": float(nrsa_t.mean()),
                "random_NRSA_subjmean": float(nrsa_r.mean()),
                "mean_delta": mean_delta,
                "ci_95_lo": ci_lo,
                "ci_95_hi": ci_hi,
                "perm_p_two_sided": p_two,
                "published_trained_nrsa": published_nrsa,
                "published_random_nrsa": published_random_nrsa,
                "published_delta": published_nrsa - published_random_nrsa,
            })

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"rows": rows, "n_subjects": n_subj,
                               "n_boot": N_BOOT, "n_perm": N_PERM}, indent=2))

    print()
    print(f"{'Model':22s} {'Emo':8s} {'D':>7s}  {'95% CI':>16s}  {'p_perm':>7s}  {'pub D':>7s}")
    print("-" * 84)
    for r in rows:
        if r.get("skipped"):
            print(f"{r['trained']:22s} {r['emotion']:8s} SKIPPED (NC<=0)")
            continue
        ci = f"[{r['ci_95_lo']:+.3f}, {r['ci_95_hi']:+.3f}]"
        print(f"{r['trained']:22s} {r['emotion']:8s} "
              f"{r['mean_delta']:+7.3f}  {ci:>16s}  "
              f"{r['perm_p_two_sided']:>7.4f}  {r['published_delta']:+7.3f}")


if __name__ == "__main__":
    main()
