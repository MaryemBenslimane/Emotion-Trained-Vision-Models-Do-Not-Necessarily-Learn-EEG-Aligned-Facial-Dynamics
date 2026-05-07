"""Cross-validated Delta_paired and multi-seed Delta_max.

Three delta variants are computed in this script.  They differ in *where*
the argmax cell is selected and what is averaged afterwards:

1) Within-sample paired delta (NRSA, *not* the primary statistic).
   Picks the trained model's argmax across the full grid using all subjects,
   and reports Delta = NRSA_trained - NRSA_random at that cell.  This is
   the headline number used to motivate further analysis but is biased by
   peak selection on the same subjects used for inference.  It is not the
   statistic on which the paper's claims rest; see Delta_paired_CV below.

2) **Cross-validated same-coordinate delta (PRIMARY STATISTIC).**
   For each held-out subject s, the trained-model argmax cell ``c*(-s)``
   is selected using the other N-1 subjects.  Trained and random NRSA are
   then evaluated *at the same cell* on the held-out subject and the
   per-subject difference is aggregated by bootstrap CI + paired sign-flip
   permutation.  This is the cell-matched, unbiased delta the paper
   relies on.

3) Multi-seed Delta_max (max-vs-max).
   For each random seed, recompute the random model's argmax cell
   ``c*_random[seed]`` and evaluate
     Delta_max[seed] = NRSA_trained(c*_trained) - NRSA_random[seed](c*_random[seed]).
   Report mean +/- std across seeds (42, 7, 13, 29).  This is informative
   about how much "headroom" a random model has under double dipping.

A fourth output is the raw Spearman variant of (2): same LOO argmax, but
without dividing by NC, so the per-subject delta is on the native
correlation scale.  Random seeds are averaged within each subject before
group inference.

Operates on per-emotion RDMs (sliced to 6 stims of one emotion each) using
ROI-averaged EEG.  Outputs:

* ``results/rsa/cv_delta.json``                          -- (1) and (2) and (3)
* ``results/rsa/raw_cv_delta_subject_inference.json``    -- raw variant of (2)
"""
from __future__ import annotations

import json
from pathlib import Path

import yaml
import numpy as np
from scipy.stats import rankdata

_CFG = yaml.safe_load(open(Path(__file__).resolve().parents[2] / "configs" / "paths.yaml"))
_P = {k: Path(v) for k, v in _CFG["paths"].items()}

EEG_DIR   = _P["eeg_rdm_dir"]
MODEL_DIR  = _P["model_rdm_dir"]
SUMMARY    = _P["rsa_dir"] / "normalized_summary.json"
OUT        = _P["rsa_dir"] / "cv_delta.json"
OUT_RAW    = _P["rsa_dir"] / "raw_cv_delta_subject_inference.json"

PAIRS = [
    ("cnn2d_caer", ["cnn2d_caer_random.npy",
                    "cnn2d_caer_random_seed7.npy",
                    "cnn2d_caer_random_seed13.npy",
                    "cnn2d_caer_random_seed29.npy"]),
    ("cnn3d_caer", ["cnn3d_caer_random.npy",
                    "cnn3d_caer_random_seed7.npy",
                    "cnn3d_caer_random_seed13.npy",
                    "cnn3d_caer_random_seed29.npy"]),
    ("dinov2_temporal", ["dinov2_temporal_random.npy",
                         "dinov2_temporal_random_seed7.npy",
                         "dinov2_temporal_random_seed13.npy",
                         "dinov2_temporal_random_seed29.npy"]),
    ("resnet18_affectnet", ["resnet18_affectnet_random.npy",
                            "resnet18_affectnet_random_seed7.npy",
                            "resnet18_affectnet_random_seed13.npy",
                            "resnet18_affectnet_random_seed29.npy"]),
    ("vggface_affectnet", ["vggface_affectnet_random.npy",
                           "vggface_affectnet_random_seed7.npy",
                           "vggface_affectnet_random_seed13.npy",
                           "vggface_affectnet_random_seed29.npy"]),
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
    """Return the upper-triangle (k=1) entries from the last two axes."""
    n = rdm.shape[-1]
    iu = np.triu_indices(n, k=1)
    return rdm[..., iu[0], iu[1]]


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation between two 1-D vectors; NaN if degenerate."""
    rx = rankdata(x); ry = rankdata(y)
    if np.std(rx) == 0 or np.std(ry) == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def slice_emotion(rdm: np.ndarray, emo: str) -> np.ndarray:
    """Slice the last two axes of an RDM to the per-emotion sub-matrix."""
    idx = EMOTION_INDICES[emo]
    return rdm[..., idx[:, None], idx[None, :]]


def loo_upper_pipeline(subj_vecs: np.ndarray) -> float:
    """Pipeline-style upper noise ceiling: rank then mean-rank correlate."""
    s_rank = np.stack([rankdata(v) for v in subj_vecs], axis=0)
    grp_rank = s_rank.mean(axis=0)
    s_c = s_rank - s_rank.mean(axis=-1, keepdims=True)
    g_c = grp_rank - grp_rank.mean()
    s_norm = np.linalg.norm(s_c, axis=-1)
    g_norm = float(np.linalg.norm(g_c))
    if g_norm < 1e-12:
        return 0.0
    return float(np.mean((s_c @ g_c) / (s_norm * g_norm + 1e-12)))


def main() -> None:
    """Compute all delta variants for every (model, emotion) pair and dump JSON."""
    summary = json.load(open(SUMMARY))
    subj_files = sorted(p for p in EEG_DIR.glob("*_windowed_rdms.npy")
                        if not p.name.startswith("group_average"))
    _s = np.stack([np.load(p) for p in subj_files], axis=0)
    eeg_full = _s.mean(axis=1) if _s.ndim == 5 else _s  # (S, 317, 18, 18)
    n_subj = eeg_full.shape[0]
    print(f"Loaded {n_subj} subjects, EEG {eeg_full.shape}")

    rows: list[dict] = []
    raw_rows: list[dict] = []
    for trained_tag, rand_files in PAIRS:
        m_trained = np.load(MODEL_DIR / f"{trained_tag}.npy")  # (L, T, 18, 18)
        randoms: list[tuple[str, np.ndarray]] = []
        for f in rand_files:
            p = MODEL_DIR / f
            if p.exists():
                seed_label = "seed42" if "_seed" not in f else f.split("_seed")[1].split(".")[0]
                randoms.append((f"seed{seed_label}" if not seed_label.startswith("seed") else seed_label, np.load(p)))
        if not randoms:
            continue

        n_layer, n_modeltime = m_trained.shape[:2]

        for emo in EMOTIONS:
            m_t_emo = slice_emotion(m_trained, emo)        # (L, T, k, k)
            eeg_emo = slice_emotion(eeg_full, emo)         # (S, 317, k, k)
            eeg_emo_vecs_all = upper_tri(eeg_emo)          # (S, 317, P)
            m_t_vecs = upper_tri(m_t_emo)                  # (L, T, P)

            mt_rank = np.apply_along_axis(rankdata, -1, m_t_vecs)  # (L, T, P)
            mt_c = mt_rank - mt_rank.mean(axis=-1, keepdims=True)
            mt_norm = np.linalg.norm(mt_c, axis=-1, keepdims=True)
            mt_z = np.divide(mt_c, np.clip(mt_norm, 1e-12, None))   # (L, T, P)

            eeg_rank = np.apply_along_axis(rankdata, -1, eeg_emo_vecs_all)
            eeg_c = eeg_rank - eeg_rank.mean(axis=-1, keepdims=True)
            eeg_norm = np.linalg.norm(eeg_c, axis=-1, keepdims=True)
            eeg_z = np.divide(eeg_c, np.clip(eeg_norm, 1e-12, None))  # (S, W, P)

            rand_z: list[tuple[str, np.ndarray]] = []
            for seed_label, mr in randoms:
                mr_emo = slice_emotion(mr, emo)
                mr_vecs = upper_tri(mr_emo)
                mr_rank = np.apply_along_axis(rankdata, -1, mr_vecs)
                mr_c = mr_rank - mr_rank.mean(axis=-1, keepdims=True)
                mr_norm = np.linalg.norm(mr_c, axis=-1, keepdims=True)
                mr_z_arr = np.divide(mr_c, np.clip(mr_norm, 1e-12, None))
                rand_z.append((seed_label, mr_z_arr))

            cv_paired_per_subj = np.full(n_subj, np.nan)
            cv_paired_per_subj_per_seed: list[np.ndarray] = [np.full(n_subj, np.nan) for _ in rand_z]

            raw_trained_per_subj: np.ndarray = np.full(n_subj, np.nan)
            raw_random_per_subj_per_seed: list[np.ndarray] = [np.full(n_subj, np.nan) for _ in rand_z]
            nc_at_coord_per_subj: np.ndarray = np.full(n_subj, np.nan)

            sum_eeg_rank = eeg_rank.sum(axis=0)  # (W, P)
            for s in range(n_subj):
                loo_mean_rank = (sum_eeg_rank - eeg_rank[s]) / (n_subj - 1)  # (W, P)
                grp_c = loo_mean_rank - loo_mean_rank.mean(axis=-1, keepdims=True)
                grp_norm = np.linalg.norm(grp_c, axis=-1, keepdims=True)
                grp_z = np.divide(grp_c, np.clip(grp_norm, 1e-12, None))   # (W, P)

                grp_trained_rsa = np.einsum("wp,ltp->wlt", grp_z, mt_z)
                w_star, l_star, t_star = np.unravel_index(
                    int(np.nanargmax(grp_trained_rsa)), grp_trained_rsa.shape
                )

                ho_rsa_trained = float(eeg_z[s, w_star] @ mt_z[l_star, t_star])
                train_eeg_vecs = np.delete(eeg_emo_vecs_all, s, axis=0)[:, w_star]  # (S-1, P)
                nc_train = loo_upper_pipeline(train_eeg_vecs)
                if nc_train <= 1e-6:
                    continue
                cv_paired_per_subj[s] = ho_rsa_trained / nc_train
                raw_trained_per_subj[s] = ho_rsa_trained
                nc_at_coord_per_subj[s] = nc_train
                for k, (_label, mr_z_arr) in enumerate(rand_z):
                    ho_rsa_rand = float(eeg_z[s, w_star] @ mr_z_arr[l_star, t_star])
                    cv_paired_per_subj_per_seed[k][s] = (
                        cv_paired_per_subj[s] - ho_rsa_rand / nc_train
                    )
                    raw_random_per_subj_per_seed[k][s] = ho_rsa_rand

            per_seed_cv = {}
            valid = ~np.isnan(cv_paired_per_subj)
            for (label, _), arr in zip(rand_z, cv_paired_per_subj_per_seed):
                vals = arr[valid]
                if len(vals) == 0:
                    continue
                boots = np.array([
                    vals[RNG.integers(0, len(vals), len(vals))].mean()
                    for _ in range(N_BOOT)
                ])
                obs_abs = abs(vals.mean())
                null = np.empty(N_PERM)
                for k in range(N_PERM):
                    signs = RNG.choice([-1.0, 1.0], size=len(vals))
                    null[k] = (signs * vals).mean()
                p_two = float((np.abs(null) >= obs_abs).mean())
                per_seed_cv[label] = {
                    "mean": float(vals.mean()),
                    "ci_lo": float(np.percentile(boots, 2.5)),
                    "ci_hi": float(np.percentile(boots, 97.5)),
                    "p_perm": p_two,
                    "n_subj_used": int(len(vals)),
                }

            seed_means = np.array([per_seed_cv[lab]["mean"] for lab in per_seed_cv])
            cv_paired_seedagg_mean = float(seed_means.mean())
            cv_paired_seedagg_std  = float(seed_means.std(ddof=1)) if len(seed_means) > 1 else float("nan")

            n_seeds = len(raw_random_per_subj_per_seed)
            raw_random_seedavg: np.ndarray = np.nanmean(
                np.stack(raw_random_per_subj_per_seed, axis=0), axis=0
            )

            raw_valid = ~np.isnan(raw_trained_per_subj) & ~np.isnan(raw_random_seedavg)
            raw_trained_v = raw_trained_per_subj[raw_valid]
            raw_random_v  = raw_random_seedavg[raw_valid]
            delta_raw     = raw_trained_v - raw_random_v

            raw_rows.append({
                "trained": trained_tag,
                "emotion": emo,
                "n_subjects_used": int(raw_valid.sum()),
                "n_seeds": n_seeds,
                "raw_trained_mean": float(raw_trained_v.mean()) if len(delta_raw) > 0 else float("nan"),
                "raw_random_mean":  float(raw_random_v.mean())  if len(delta_raw) > 0 else float("nan"),
                "raw_delta_per_subject":           delta_raw.tolist()     if len(delta_raw) > 0 else [],
                "raw_trained_per_subject":         raw_trained_v.tolist() if len(delta_raw) > 0 else [],
                "raw_random_per_subject_seedavg":  raw_random_v.tolist()  if len(delta_raw) > 0 else [],
            })

            sum_eeg_full_rank = sum_eeg_rank
            grp_full_c = sum_eeg_full_rank / n_subj
            grp_full_c -= grp_full_c.mean(axis=-1, keepdims=True)
            grp_full_norm = np.linalg.norm(grp_full_c, axis=-1, keepdims=True)
            grp_full_z = np.divide(grp_full_c, np.clip(grp_full_norm, 1e-12, None))  # (W, P)

            grp_trained_full_rsa = np.einsum("wp,ltp->wlt", grp_full_z, mt_z)
            w_t, l_t, t_t = np.unravel_index(int(np.nanargmax(grp_trained_full_rsa)),
                                             grp_trained_full_rsa.shape)
            nc_full_trained = loo_upper_pipeline(eeg_emo_vecs_all[:, w_t])
            nrsa_trained_full = grp_trained_full_rsa[w_t, l_t, t_t] / max(nc_full_trained, 1e-6)

            delta_max_per_seed = {}
            for label, mr_z_arr in rand_z:
                grp_random_full_rsa = np.einsum("wp,ltp->wlt", grp_full_z, mr_z_arr)
                w_r, l_r, t_r = np.unravel_index(
                    int(np.nanargmax(grp_random_full_rsa)), grp_random_full_rsa.shape
                )
                nc_full_random = loo_upper_pipeline(eeg_emo_vecs_all[:, w_r])
                nrsa_rand_at_argmax = grp_random_full_rsa[w_r, l_r, t_r] / max(nc_full_random, 1e-6)
                delta_max_per_seed[label] = float(nrsa_trained_full - nrsa_rand_at_argmax)

            dmax_vals = np.array(list(delta_max_per_seed.values()))
            dmax_mean = float(dmax_vals.mean())
            dmax_std = float(dmax_vals.std(ddof=1)) if len(dmax_vals) > 1 else float("nan")

            rows.append({
                "trained": trained_tag,
                "emotion": emo,
                "n_subjects": int(n_subj),
                "cv_delta_paired_per_seed": per_seed_cv,
                "cv_delta_paired_seedagg_mean": cv_paired_seedagg_mean,
                "cv_delta_paired_seedagg_std":  cv_paired_seedagg_std,
                "trained_NRSA_full": float(nrsa_trained_full),
                "delta_max_per_seed": delta_max_per_seed,
                "delta_max_mean": dmax_mean,
                "delta_max_std":  dmax_std,
                "n_seeds": len(rand_z),
            })

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"rows": rows, "n_subjects": n_subj,
                               "n_boot": N_BOOT, "n_perm": N_PERM}, indent=2))

    OUT_RAW.parent.mkdir(parents=True, exist_ok=True)
    OUT_RAW.write_text(json.dumps({"n_subjects": n_subj, "n_boot": N_BOOT,
                                   "n_perm": N_PERM, "rows": raw_rows}, indent=2))
    print(f"[ok] raw subject-level inference -> {OUT_RAW}")

    print()
    print(f"{'Model':22s} {'Emo':8s} {'CV Dp seed-agg':>16s} {'Dmax mean+/-std':>16s} {'n':>3s}")
    print("-" * 75)
    for r in rows:
        cvstr = f"{r['cv_delta_paired_seedagg_mean']:+.3f}+/-{r['cv_delta_paired_seedagg_std']:.3f}"
        dmstr = f"{r['delta_max_mean']:+.3f}+/-{r['delta_max_std']:.3f}"
        print(f"{r['trained']:22s} {r['emotion']:8s} {cvstr:>16s} {dmstr:>16s} {r['n_seeds']:>3d}")

    if raw_rows:
        print()
        print("Raw Spearman CV Delta -- all emotions")
        print(f"{'Model':22s} {'Emo':8s} {'Trained r':>10s} {'Random r':>10s} {'N_pos':>6s} {'N_neg':>6s}")
        print("-" * 68)
        for r in raw_rows:
            deltas = r["raw_delta_per_subject"]
            n_pos = sum(1 for d in deltas if d > 0)
            n_neg = sum(1 for d in deltas if d < 0)
            print(f"{r['trained']:22s} {r['emotion']:8s} {r['raw_trained_mean']:>+10.3f} "
                  f"{r['raw_random_mean']:>+10.3f} {n_pos:>6d} {n_neg:>6d}")


if __name__ == "__main__":
    main()
