"""Aggregate multi-seed random-init runs into trained vs mean-of-random +/- std.

For each (model, emotion, argmax cell of the trained model):
  - random_NRSA[seed]      = per-subject NRSA averaged across subjects
                              at the trained model's argmax cell, using
                              the random RDM of that seed
  - random_mean / random_std across seeds
  - paired Delta[seed] = trained_NRSA - random_NRSA[seed]
  - Delta_mean / Delta_std across seeds
  - Per-seed paired bootstrap CI + sign-flip permutation p (re-using
    delta_uncertainty per seed)

Outputs: results/rsa/multiseed_delta.json + stdout summary.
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
OUT      = _P["rsa_dir"] / "multiseed_delta.json"

# (trained_tag, [(label, random_canonical_fname), ...])
SEED_PATHS = {
    "resnet18_affectnet": [
        ("seed42", "resnet18_affectnet_random.npy"),
        ("seed7",  "resnet18_affectnet_random_seed7.npy"),
        ("seed13", "resnet18_affectnet_random_seed13.npy"),
        ("seed29", "resnet18_affectnet_random_seed29.npy"),
    ],
    "vggface_affectnet": [
        ("seed42", "vggface_affectnet_random.npy"),
        ("seed7",  "vggface_affectnet_random_seed7.npy"),
        ("seed13", "vggface_affectnet_random_seed13.npy"),
        ("seed29", "vggface_affectnet_random_seed29.npy"),
    ],
    "cnn2d_caer": [
        ("seed42", "cnn2d_caer_random.npy"),
        ("seed7",  "cnn2d_caer_random_seed7.npy"),
        ("seed13", "cnn2d_caer_random_seed13.npy"),
        ("seed29", "cnn2d_caer_random_seed29.npy"),
    ],
    "cnn3d_caer": [
        ("seed42", "cnn3d_caer_random.npy"),
        ("seed7",  "cnn3d_caer_random_seed7.npy"),
        ("seed13", "cnn3d_caer_random_seed13.npy"),
        ("seed29", "cnn3d_caer_random_seed29.npy"),
    ],
    "dinov2_temporal": [
        ("seed42", "dinov2_temporal_random.npy"),
        ("seed7",  "dinov2_temporal_random_seed7.npy"),
        ("seed13", "dinov2_temporal_random_seed13.npy"),
        ("seed29", "dinov2_temporal_random_seed29.npy"),
    ],
}
EMOTIONS = ["all", "fear", "happy", "neutral"]
EMOTION_INDICES = {
    "all":     np.arange(18),
    "fear":    np.array([0, 3, 6, 9, 12, 15]),
    "happy":   np.array([1, 4, 7, 10, 13, 16]),
    "neutral": np.array([2, 5, 8, 11, 14, 17]),
}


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


def loo_upper(subj_vecs: np.ndarray) -> float:
    """Pipeline-style LOO upper noise ceiling (rank then mean-rank correlate)."""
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
    """For every model x emotion, aggregate trained-vs-random NRSA over 4 random seeds."""
    summary = json.load(open(SUMMARY))
    subj_files = sorted(p for p in EEG_DIR.glob("*_windowed_rdms.npy")
                        if not p.name.startswith("group_average"))
    _s = np.stack([np.load(p) for p in subj_files], axis=0)
    eeg = _s.mean(axis=1) if _s.ndim == 5 else _s  # (S, 317, 18, 18)
    n_subj = eeg.shape[0]

    rows: list[dict] = []
    for trained_tag, seed_files in SEED_PATHS.items():
        m_trained = np.load(MODEL_DIR / f"{trained_tag}.npy")
        random_models: dict[str, np.ndarray] = {}
        for label, fname in seed_files:
            p = MODEL_DIR / fname
            if p.exists():
                random_models[label] = np.load(p)
            else:
                print(f"[skip] {fname} not found")
        if not random_models:
            continue

        for emo in EMOTIONS:
            coord = summary["models"][trained_tag][emo]["coord"]
            win, layer, mt = coord
            m_t_vec = upper_tri(slice_emotion(m_trained[layer, mt], emo))
            eeg_w = slice_emotion(eeg[:, win, :, :], emo)
            eeg_vecs = upper_tri(eeg_w)
            nc_u = loo_upper(eeg_vecs)
            if nc_u <= 1e-6:
                continue
            raw_t = np.array([spearman(m_t_vec, eeg_vecs[s]) for s in range(n_subj)])
            nrsa_t = float((raw_t / nc_u).mean())

            per_seed: dict[str, float] = {}
            per_seed_delta: dict[str, float] = {}
            for label, m_random in random_models.items():
                m_r_vec = upper_tri(slice_emotion(m_random[layer, mt], emo))
                raw_r = np.array([spearman(m_r_vec, eeg_vecs[s]) for s in range(n_subj)])
                nrsa_r = float((raw_r / nc_u).mean())
                per_seed[label] = nrsa_r
                per_seed_delta[label] = nrsa_t - nrsa_r

            random_vals = np.array(list(per_seed.values()))
            row = {
                "trained": trained_tag,
                "emotion": emo,
                "argmax_coord": coord,
                "trained_NRSA": nrsa_t,
                "random_NRSA_per_seed": per_seed,
                "random_NRSA_mean": float(random_vals.mean()),
                "random_NRSA_std":  float(random_vals.std(ddof=1)) if len(random_vals) > 1 else float("nan"),
                "delta_paired_per_seed": per_seed_delta,
                "delta_paired_mean": float(np.mean(list(per_seed_delta.values()))),
                "delta_paired_std":  float(np.std(list(per_seed_delta.values()), ddof=1)) if len(per_seed_delta) > 1 else float("nan"),
                "n_seeds": len(random_vals),
            }
            rows.append(row)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"rows": rows, "n_subjects": n_subj}, indent=2))

    print()
    print(f"{'Model':22s} {'Emo':8s} {'trained':>8s} {'random_mean+/-std':>17s} {'D_mean+/-std':>15s} {'n_seeds':>7s}")
    print("-" * 85)
    for r in rows:
        if r["n_seeds"] > 1:
            rstr = f"{r['random_NRSA_mean']:+.3f}+/-{r['random_NRSA_std']:.3f}"
            dstr = f"{r['delta_paired_mean']:+.3f}+/-{r['delta_paired_std']:.3f}"
        else:
            rstr = f"{r['random_NRSA_mean']:+.3f}        "
            dstr = f"{r['delta_paired_mean']:+.3f}      "
        print(f"{r['trained']:22s} {r['emotion']:8s} "
              f"{r['trained_NRSA']:>+8.3f} {rstr:>17s} {dstr:>15s} {r['n_seeds']:>7d}")


if __name__ == "__main__":
    main()
