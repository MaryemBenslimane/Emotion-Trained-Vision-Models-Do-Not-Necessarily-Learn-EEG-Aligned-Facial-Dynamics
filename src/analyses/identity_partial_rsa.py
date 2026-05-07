"""Partial-RSA identity control.

This repository accompanies an anonymous NeurIPS 2026 submission.

Builds an actor-identity RDM (D_id[i,j] = 0 if same actor, 1 otherwise).

Tests two questions:
  Q1. How much do EEG and model RDMs intrinsically reflect actor identity?
      Reports per-subject Spearman(EEG_RDM, identity_RDM) at each model's
      argmax window, plus Spearman(model_RDM, identity_RDM) at each model's
      argmax (layer, modeltime).

  Q2. Does model-brain alignment survive after partialling out identity?
      For each model's all-stimulus argmax (window, layer, modeltime),
      computes per-subject standard Spearman vs partial Spearman (controlling
      for identity). Reports paired comparison.

Per-emotion (6 stim, all different actors) RDMs are degenerate for partial
RSA because the per-emotion identity submatrix is constant; we report this
explicitly rather than trying to compute a partial.

Outputs: results/rsa/identity_partial.json + stdout summary.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import yaml
import numpy as np
from scipy.stats import rankdata

_CFG = yaml.safe_load(open(Path(__file__).resolve().parents[2] / "configs" / "paths.yaml"))
_P = {k: Path(v) for k, v in _CFG["paths"].items()}

EEG_DIR  = _P["eeg_rdm_dir"]
MODEL_DIR = _P["model_rdm_dir"]
SUMMARY  = _P["rsa_dir"] / "normalized_summary.json"
OUT      = _P["rsa_dir"] / "identity_partial.json"

MODELS = [
    "cnn2d_caer", "cnn3d_caer", "dinov2_temporal",
    "resnet18_affectnet", "vggface_affectnet", "qwen_vl",
]


def actor_identity_rdm(n_actors: int = 6, n_emotions_per_actor: int = 3) -> np.ndarray:
    """18x18 RDM: 0 if same actor, 1 otherwise (diag = 0)."""
    n = n_actors * n_emotions_per_actor
    actor = np.arange(n) // n_emotions_per_actor
    rdm = (actor[:, None] != actor[None, :]).astype(np.float32)
    return rdm


def upper_tri(rdm: np.ndarray) -> np.ndarray:
    """Upper-triangle (k=1) flatten of the last two axes."""
    n = rdm.shape[-1]
    iu = np.triu_indices(n, k=1)
    return rdm[..., iu[0], iu[1]]


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Plain Spearman corr between two 1-D vectors."""
    rx = rankdata(x)
    ry = rankdata(y)
    if np.std(rx) == 0 or np.std(ry) == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """Partial Spearman corr between x and y, controlling for z.

    Uses ranked variables and Pearson partial-correlation formula:
      r_xy.z = (r_xy - r_xz * r_yz) / sqrt((1 - r_xz^2) * (1 - r_yz^2))
    """
    rx = rankdata(x); ry = rankdata(y); rz = rankdata(z)
    if np.std(rx) == 0 or np.std(ry) == 0 or np.std(rz) == 0:
        return float("nan")
    r_xy = float(np.corrcoef(rx, ry)[0, 1])
    r_xz = float(np.corrcoef(rx, rz)[0, 1])
    r_yz = float(np.corrcoef(ry, rz)[0, 1])
    denom = np.sqrt(max(1e-12, (1.0 - r_xz**2) * (1.0 - r_yz**2)))
    return (r_xy - r_xz * r_yz) / denom


def loo_noise_ceiling(subj_rdms: np.ndarray) -> tuple[float, float]:
    """LOO upper / lower noise ceilings on a (n_subj, n_pairs) matrix of upper-tri vectors."""
    n = subj_rdms.shape[0]
    group_mean = subj_rdms.mean(axis=0)
    upper = float(np.mean([spearman(subj_rdms[i], group_mean) for i in range(n)]))
    lower_vals = []
    for i in range(n):
        loo_mean = (subj_rdms.sum(axis=0) - subj_rdms[i]) / (n - 1)
        lower_vals.append(spearman(subj_rdms[i], loo_mean))
    lower = float(np.mean(lower_vals))
    return upper, lower


def main() -> None:
    """Compute identity partial-RSA at the all-stim argmax for every model."""
    summary = json.load(open(SUMMARY))
    id_rdm = actor_identity_rdm()
    id_vec = upper_tri(id_rdm)
    print(f"Identity RDM upper-tri: {len(id_vec)} pairs, "
          f"{int(id_vec.sum())} different-actor + {int((id_vec == 0).sum())} same-actor")

    subj_files = sorted(p for p in EEG_DIR.glob("*_windowed_rdms.npy")
                        if not p.name.startswith("group_average"))
    subj_ids = [p.name.replace("_windowed_rdms.npy", "") for p in subj_files]
    print(f"Loading {len(subj_files)} subjects: {subj_ids}")
    _s = np.stack([np.load(p) for p in subj_files], axis=0)
    eeg = _s.mean(axis=1) if _s.ndim == 5 else _s  # (n_subj, 317, 18, 18)
    print(f"EEG tensor shape: {eeg.shape}")

    rows: list[dict] = []
    for tag in MODELS:
        model = np.load(MODEL_DIR / f"{tag}.npy")  # (L, T, 18, 18)
        coord = summary["models"][tag]["all"]["coord"]
        win, layer, mt = coord
        std_nrsa_reported = summary["models"][tag]["all"]["normalized_rsa"]
        nc_upper_reported = summary["models"][tag]["all"]["nc_upper"]

        m_vec = upper_tri(model[layer, mt])  # (153,)
        eeg_at_w = eeg[:, win, :, :]  # (n_subj, 18, 18)
        eeg_vecs = upper_tri(eeg_at_w)  # (n_subj, 153)

        m_id = spearman(m_vec, id_vec)
        eeg_id = float(np.mean([spearman(eeg_vecs[i], id_vec)
                                for i in range(eeg_vecs.shape[0])]))

        std_per_subj = np.array(
            [spearman(m_vec, eeg_vecs[i]) for i in range(eeg_vecs.shape[0])]
        )
        par_per_subj = np.array(
            [partial_spearman(m_vec, eeg_vecs[i], id_vec)
             for i in range(eeg_vecs.shape[0])]
        )
        std_mean = float(std_per_subj.mean())
        par_mean = float(par_per_subj.mean())

        nc_u, nc_l = loo_noise_ceiling(eeg_vecs)

        std_nrsa = std_mean / max(nc_u, 1e-6)
        par_nrsa = par_mean / max(nc_u, 1e-6)

        rows.append({
            "model": tag,
            "argmax_coord": coord,
            "n_subjects": int(eeg_vecs.shape[0]),
            "model_vs_identity_spearman": m_id,
            "eeg_vs_identity_spearman_mean": eeg_id,
            "standard_rsa_mean": std_mean,
            "partial_rsa_mean": par_mean,
            "nc_upper": nc_u,
            "nc_lower": nc_l,
            "standard_nrsa": std_nrsa,
            "partial_nrsa": par_nrsa,
            "delta_identity_drop": std_nrsa - par_nrsa,
            "summary_nrsa_for_check": std_nrsa_reported,
            "summary_nc_upper_for_check": nc_upper_reported,
        })

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"rows": rows, "n_subjects": int(eeg.shape[0])}, indent=2))

    print()
    print(f"{'Model':22s} {'std_NRSA':>9s} {'par_NRSA':>9s} {'drop':>6s} "
          f"{'m.id':>6s} {'eeg.id':>7s} {'NCu':>6s}")
    print("-" * 76)
    for r in rows:
        print(f"{r['model']:22s} "
              f"{r['standard_nrsa']:>+9.3f} {r['partial_nrsa']:>+9.3f} "
              f"{r['delta_identity_drop']:>+6.3f} "
              f"{r['model_vs_identity_spearman']:>+6.3f} "
              f"{r['eeg_vs_identity_spearman_mean']:>+7.3f} "
              f"{r['nc_upper']:>6.3f}")
    print()
    print("Per-emotion partial RSA: NOT reported. Within an emotion the 6 stimuli")
    print("are 6 different actors, so the identity submatrix is constant (all 1s")
    print("off-diagonal) and the partial correlation is degenerate. The design")
    print("does not separate identity from emotion within a single-emotion RDM.")


if __name__ == "__main__":
    main()
