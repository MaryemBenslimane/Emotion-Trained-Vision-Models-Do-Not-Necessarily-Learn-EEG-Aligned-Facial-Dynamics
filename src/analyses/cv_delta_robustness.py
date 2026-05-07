"""Robustness checks for cross-validated Delta_paired.

Two checks:

(a) NC-threshold robustness:
    Recompute the LOO-CV Delta_paired_CV with the per-fold argmax restricted
    to cells whose training-subject upper noise ceiling exceeds tau, for
    tau in {0.00, 0.05, 0.10, 0.15}. If the sign and approximate magnitude
    of the CAER fear effect persist under stricter NC thresholds, the result
    is robust to "low-NC denominator inflation".

(b) Raw RSA at CV-selected cells:
    For each (model, fear) pair, also report the mean across LOO folds of:
      - held-out trained raw Spearman at the CV-selected cell;
      - held-out random raw Spearman at the same cell, averaged over seeds;
      - upper noise ceiling at that cell (training-subject LOO upper);
      - normalized Delta_paired_CV.

Outputs results/rsa/cv_delta_robustness.json + stdout summary.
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
OUT      = _P["rsa_dir"] / "cv_delta_robustness.json"

PAIRS = [
    ("cnn2d_caer",       ["cnn2d_caer_random.npy",       "cnn2d_caer_random_seed7.npy",       "cnn2d_caer_random_seed13.npy",       "cnn2d_caer_random_seed29.npy"]),
    ("cnn3d_caer",       ["cnn3d_caer_random.npy",       "cnn3d_caer_random_seed7.npy",       "cnn3d_caer_random_seed13.npy",       "cnn3d_caer_random_seed29.npy"]),
    ("dinov2_temporal",  ["dinov2_temporal_random.npy",  "dinov2_temporal_random_seed7.npy",  "dinov2_temporal_random_seed13.npy",  "dinov2_temporal_random_seed29.npy"]),
    ("resnet18_affectnet", ["resnet18_affectnet_random.npy", "resnet18_affectnet_random_seed7.npy", "resnet18_affectnet_random_seed13.npy", "resnet18_affectnet_random_seed29.npy"]),
    ("vggface_affectnet",  ["vggface_affectnet_random.npy",  "vggface_affectnet_random_seed7.npy",  "vggface_affectnet_random_seed13.npy",  "vggface_affectnet_random_seed29.npy"]),
]
EMOTIONS = ["fear"]  # robustness focus is fear; can extend
EMOTION_INDICES = {
    "all":     np.arange(18),
    "fear":    np.array([0, 3, 6, 9, 12, 15]),
    "happy":   np.array([1, 4, 7, 10, 13, 16]),
    "neutral": np.array([2, 5, 8, 11, 14, 17]),
}
NC_THRESHOLDS = [0.00, 0.05, 0.10, 0.15]


def upper_tri(rdm: np.ndarray) -> np.ndarray:
    """Upper-triangle (k=1) flatten of the last two axes."""
    n = rdm.shape[-1]
    iu = np.triu_indices(n, k=1)
    return rdm[..., iu[0], iu[1]]


def slice_emotion(rdm: np.ndarray, emo: str) -> np.ndarray:
    """Per-emotion 6x6 sub-matrix of an 18x18 RDM."""
    idx = EMOTION_INDICES[emo]
    return rdm[..., idx[:, None], idx[None, :]]


def main() -> None:
    """Run NC-threshold and raw-RSA-at-CV-cells robustness checks; dump JSON + table."""
    summary = json.load(open(SUMMARY))
    subj_files = sorted(p for p in EEG_DIR.glob("*_windowed_rdms.npy")
                        if not p.name.startswith("group_average"))
    _s = np.stack([np.load(p) for p in subj_files], axis=0)
    eeg_full = _s.mean(axis=1) if _s.ndim == 5 else _s  # (S, 317, 18, 18)
    n_subj = eeg_full.shape[0]
    n_window = eeg_full.shape[1]
    print(f"Loaded {n_subj} subjects, EEG {eeg_full.shape}")

    rows: list[dict] = []
    for trained_tag, rand_files in PAIRS:
        m_trained = np.load(MODEL_DIR / f"{trained_tag}.npy")
        randoms = []
        for f in rand_files:
            p = MODEL_DIR / f
            if p.exists():
                lab = "seed42" if "_seed" not in f else "seed" + f.split("_seed")[1].split(".")[0]
                randoms.append((lab, np.load(p)))
        if not randoms:
            continue

        for emo in EMOTIONS:
            m_t_emo = slice_emotion(m_trained, emo)
            eeg_emo = slice_emotion(eeg_full, emo)
            eeg_emo_vecs = upper_tri(eeg_emo)              # (S, 317, P)
            m_t_vecs = upper_tri(m_t_emo)                  # (L, T, P)

            mt_rank = np.apply_along_axis(rankdata, -1, m_t_vecs)
            mt_c = mt_rank - mt_rank.mean(axis=-1, keepdims=True)
            mt_norm = np.linalg.norm(mt_c, axis=-1, keepdims=True)
            mt_z = np.divide(mt_c, np.clip(mt_norm, 1e-12, None))

            eeg_rank = np.apply_along_axis(rankdata, -1, eeg_emo_vecs)
            eeg_c = eeg_rank - eeg_rank.mean(axis=-1, keepdims=True)
            eeg_norm = np.linalg.norm(eeg_c, axis=-1, keepdims=True)
            eeg_z = np.divide(eeg_c, np.clip(eeg_norm, 1e-12, None))

            rand_z = []
            for lab, mr in randoms:
                mr_emo = slice_emotion(mr, emo)
                mr_vecs = upper_tri(mr_emo)
                mr_rank = np.apply_along_axis(rankdata, -1, mr_vecs)
                mr_c = mr_rank - mr_rank.mean(axis=-1, keepdims=True)
                mr_norm = np.linalg.norm(mr_c, axis=-1, keepdims=True)
                rand_z.append((lab, np.divide(mr_c, np.clip(mr_norm, 1e-12, None))))

            sum_eeg_rank = eeg_rank.sum(axis=0)  # (W, P)

            cv_delta_per_seed_thresh = {
                lab: {tau: [] for tau in NC_THRESHOLDS} for lab, _ in rand_z
            }
            raw_trained_per_seed = {lab: [] for lab, _ in rand_z}
            raw_random_per_seed  = {lab: [] for lab, _ in rand_z}
            nc_at_cv_per_seed    = {lab: [] for lab, _ in rand_z}

            for s in range(n_subj):
                loo_mean_rank = (sum_eeg_rank - eeg_rank[s]) / (n_subj - 1)  # (W, P)
                grp_c = loo_mean_rank - loo_mean_rank.mean(axis=-1, keepdims=True)
                grp_norm = np.linalg.norm(grp_c, axis=-1, keepdims=True)
                grp_z = np.divide(grp_c, np.clip(grp_norm, 1e-12, None))

                nc_train_w = np.zeros(n_window)
                for w in range(n_window):
                    eeg_z_others = np.delete(eeg_z[:, w, :], s, axis=0)  # (S-1, P)
                    nc_train_w[w] = float((eeg_z_others @ grp_z[w]).mean())

                grp_trained_rsa = np.einsum("wp,ltp->wlt", grp_z, mt_z)

                for tau in NC_THRESHOLDS:
                    valid_w = nc_train_w >= tau
                    if not valid_w.any():
                        for lab, _ in rand_z:
                            cv_delta_per_seed_thresh[lab][tau].append(np.nan)
                        continue
                    masked = grp_trained_rsa.copy()
                    masked[~valid_w] = -np.inf
                    w_star, l_star, t_star = np.unravel_index(int(np.nanargmax(masked)), masked.shape)
                    nc_train_at_star = nc_train_w[w_star]
                    if nc_train_at_star <= 1e-6:
                        for lab, _ in rand_z:
                            cv_delta_per_seed_thresh[lab][tau].append(np.nan)
                        continue
                    ho_rsa_trained = float(eeg_z[s, w_star] @ mt_z[l_star, t_star])
                    nrsa_t = ho_rsa_trained / nc_train_at_star
                    for lab, mr_z_arr in rand_z:
                        ho_rsa_rand = float(eeg_z[s, w_star] @ mr_z_arr[l_star, t_star])
                        nrsa_r = ho_rsa_rand / nc_train_at_star
                        cv_delta_per_seed_thresh[lab][tau].append(nrsa_t - nrsa_r)
                        if tau == 0.00:
                            raw_trained_per_seed[lab].append(ho_rsa_trained)
                            raw_random_per_seed[lab].append(ho_rsa_rand)
                            nc_at_cv_per_seed[lab].append(nc_train_at_star)

            thresh_summary = {}
            for tau in NC_THRESHOLDS:
                seed_means = []
                for lab, _ in rand_z:
                    arr = np.array(cv_delta_per_seed_thresh[lab][tau])
                    arr = arr[~np.isnan(arr)]
                    if len(arr) == 0:
                        continue
                    seed_means.append(arr.mean())
                if not seed_means:
                    continue
                thresh_summary[f"tau={tau}"] = {
                    "n_seed_means": len(seed_means),
                    "delta_mean":   float(np.mean(seed_means)),
                    "delta_std":    float(np.std(seed_means, ddof=1)) if len(seed_means) > 1 else float("nan"),
                }

            raw_t_seedmean = np.array([np.mean(raw_trained_per_seed[lab])
                                       for lab, _ in rand_z])
            raw_r_seedmean = np.array([np.mean(raw_random_per_seed[lab])
                                       for lab, _ in rand_z])
            nc_seedmean    = np.array([np.mean(nc_at_cv_per_seed[lab])
                                       for lab, _ in rand_z])
            row = {
                "trained": trained_tag,
                "emotion": emo,
                "thresholds": thresh_summary,
                "raw_trained_mean_across_seeds": float(raw_t_seedmean.mean()),
                "raw_random_mean_across_seeds":  float(raw_r_seedmean.mean()),
                "nc_at_cv_cells_mean_across_seeds": float(nc_seedmean.mean()),
                "n_seeds": len(rand_z),
            }
            rows.append(row)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"rows": rows, "n_subjects": n_subj}, indent=2))

    print()
    print("(a) NC-threshold robustness for fear CV Delta_paired (mean +/- std across 4 seeds):")
    header = f"{'Model':22s} " + "  ".join([f"t={t:>4.2f}" for t in NC_THRESHOLDS])
    print(header)
    print("-" * len(header))
    for r in rows:
        cells = []
        for t in NC_THRESHOLDS:
            k = f"tau={t}"
            if k in r["thresholds"]:
                v = r["thresholds"][k]
                cells.append(f"{v['delta_mean']:+.2f}+/-{v['delta_std']:.2f}")
            else:
                cells.append("  --  ")
        print(f"{r['trained']:22s} " + "  ".join(f"{c:>9s}" for c in cells))

    print()
    print("(b) Raw RSA + NC at CV-selected cells (mean across 4 seeds, fear):")
    print(f"{'Model':22s}  {'raw_trained':>12s}  {'raw_random':>11s}  {'NC at CV cell':>13s}")
    for r in rows:
        print(f"{r['trained']:22s}  "
              f"{r['raw_trained_mean_across_seeds']:>+12.4f}  "
              f"{r['raw_random_mean_across_seeds']:>+11.4f}  "
              f"{r['nc_at_cv_cells_mean_across_seeds']:>13.4f}")


if __name__ == "__main__":
    main()
