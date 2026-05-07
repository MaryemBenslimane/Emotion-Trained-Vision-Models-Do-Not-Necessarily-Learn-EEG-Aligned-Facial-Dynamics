"""Pixel-level RDM control.

Builds a pixel-RDM from the 18 stimulus videos (mean across frames per video,
correlation distance over flattened pixels). Tests:
  (a) Spearman(pixel_RDM, EEG_RDM) per subject at the all-stimulus level --
      how much of EEG geometry tracks raw pixel differences.
  (b) For each model, partial-RSA at the all-stimulus argmax cell controlling
      for the pixel RDM:  delta_pixel = NRSA_standard - NRSA_partial.
"""
from __future__ import annotations

import json
from pathlib import Path

import yaml
import h5py
import numpy as np
from scipy.stats import rankdata

_CFG = yaml.safe_load(open(Path(__file__).resolve().parents[2] / "configs" / "paths.yaml"))
_P = {k: Path(v) for k, v in _CFG["paths"].items()}

EEG_DIR  = _P["eeg_rdm_dir"]
HDF5_DIR  = _P["hdf5_dir"]
MODEL_DIR = _P["model_rdm_dir"]
SUMMARY  = _P["rsa_dir"] / "normalized_summary.json"
OUT      = _P["rsa_dir"] / "pixel_partial.json"

MODELS = [
    "cnn2d_caer", "cnn3d_caer", "dinov2_temporal",
    "resnet18_affectnet", "vggface_affectnet", "qwen_vl",
]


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


def partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """Partial Spearman of *x* and *y* controlling for *z*."""
    rx = rankdata(x); ry = rankdata(y); rz = rankdata(z)
    if np.std(rx) == 0 or np.std(ry) == 0 or np.std(rz) == 0:
        return float("nan")
    r_xy = float(np.corrcoef(rx, ry)[0, 1])
    r_xz = float(np.corrcoef(rx, rz)[0, 1])
    r_yz = float(np.corrcoef(ry, rz)[0, 1])
    denom = np.sqrt(max(1e-12, (1.0 - r_xz**2) * (1.0 - r_yz**2)))
    return (r_xy - r_xz * r_yz) / denom


def build_pixel_rdm() -> np.ndarray:
    """For each of the 18 stimulus videos, mean-pool pixels across the 15
    available slides; build an 18x18 correlation-distance RDM."""
    pooled = np.zeros((18, 224 * 224 * 3), dtype=np.float64)
    for s in range(1, 16):
        with h5py.File(HDF5_DIR / f"Slide{s}.h5", "r") as fh:
            imgs = fh["images"][:18].astype(np.float64)  # (18, 224, 224, 3)
        pooled += imgs.reshape(18, -1)
    pooled /= 15.0
    a = pooled - pooled.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(a, axis=1, keepdims=True)
    z = a / np.clip(norms, 1e-12, None)
    rdm = 1.0 - z @ z.T
    np.fill_diagonal(rdm, 0.0)
    return rdm.astype(np.float32)


def loo_upper_pipeline(subj_vecs: np.ndarray) -> float:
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
    """Build the pixel RDM, run partial-RSA at each model's argmax, dump JSON + table."""
    pix = build_pixel_rdm()
    pix_vec = upper_tri(pix)
    summary = json.load(open(SUMMARY))

    subj_files = sorted(p for p in EEG_DIR.glob("*_windowed_rdms.npy")
                        if not p.name.startswith("group_average"))
    _s = np.stack([np.load(p) for p in subj_files], axis=0)
    eeg = _s.mean(axis=1) if _s.ndim == 5 else _s  # (S, 317, 18, 18)
    n_subj = eeg.shape[0]
    print(f"Loaded {n_subj} subjects, EEG {eeg.shape}")
    print(f"Pixel RDM: 18x18, upper-tri 153 pairs")

    rows: list[dict] = []
    for tag in MODELS:
        model = np.load(MODEL_DIR / f"{tag}.npy")
        coord = summary["models"][tag]["all"]["coord"]
        win, layer, mt = coord
        m_vec = upper_tri(model[layer, mt])
        eeg_w = eeg[:, win, :, :]
        eeg_vecs = upper_tri(eeg_w)
        nc_u = loo_upper_pipeline(eeg_vecs)

        m_pix = spearman(m_vec, pix_vec)
        eeg_pix = float(np.mean([spearman(eeg_vecs[s], pix_vec)
                                 for s in range(n_subj)]))

        std_per = np.array([spearman(m_vec, eeg_vecs[s]) for s in range(n_subj)])
        par_per = np.array([partial_spearman(m_vec, eeg_vecs[s], pix_vec)
                            for s in range(n_subj)])
        std_nrsa = float(std_per.mean() / max(nc_u, 1e-6))
        par_nrsa = float(par_per.mean() / max(nc_u, 1e-6))
        rows.append({
            "model": tag,
            "argmax_coord": coord,
            "model_vs_pixel_spearman": m_pix,
            "eeg_vs_pixel_subjmean_spearman": eeg_pix,
            "nc_upper": nc_u,
            "standard_nrsa": std_nrsa,
            "partial_nrsa_pixel": par_nrsa,
            "delta_pixel": std_nrsa - par_nrsa,
        })

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"rows": rows, "n_subjects": n_subj}, indent=2))

    print()
    print(f"{'Model':22s} {'std_NRSA':>9s} {'par_NRSA':>9s} {'d_pix':>7s} "
          f"{'m.pix':>7s} {'eeg.pix':>8s}")
    print("-" * 70)
    for r in rows:
        print(f"{r['model']:22s} "
              f"{r['standard_nrsa']:>+9.3f} {r['partial_nrsa_pixel']:>+9.3f} "
              f"{r['delta_pixel']:>+7.3f} "
              f"{r['model_vs_pixel_spearman']:>+7.3f} "
              f"{r['eeg_vs_pixel_subjmean_spearman']:>+8.3f}")


if __name__ == "__main__":
    main()
