"""Static-frame RSA control.

For each temporal model, builds a time-averaged (static) canonical RDM by
collapsing the frame axis:  (n_layer, n_frame, 18, 18) -> (n_layer, 1, 18, 18).

Runs the same RSA pipeline and writes a comparison CSV:
    model_family, variant, temporal_peak, static_peak, delta

Usage::

    python -m src.analyses.static_frame_control
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np

from src.rsa.rsa_pipeline import (
    fdr_bh, group_inference, load_subject_windowed_rdms, run_pipeline,
)
from src.utils.paths import get_paths

TEMPORAL_MODELS = ["cnn2d_caer", "cnn3d_caer", "dinov2_temporal", "qwen_vl"]
STATIC_ONLY_MODELS = ["resnet18_affectnet", "vggface_affectnet"]
EMOTIONS = ["all", "fear", "happy", "neutral"]


def _write_emotion_block(out_dir: Path, result, subjects: list[str]) -> dict:
    """Save one ``<model>/<emotion>`` RSA result plus group-test stats and FDR mask."""
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "subject_rsa.npy", result.subject_rsa)
    np.save(out_dir / "group_mean.npy",  result.group_mean)
    np.save(out_dir / "group_sem.npy",   result.group_sem)
    np.save(out_dir / "nc_upper.npy",    result.nc_upper)
    np.save(out_dir / "nc_lower.npy",    result.nc_lower)
    np.save(out_dir / "subjects.npy",    np.array(subjects, dtype=object))
    stats = group_inference(result.subject_rsa)
    np.save(out_dir / "group_t.npy",     stats["t"])
    np.save(out_dir / "group_p_t.npy",   stats["p_t"])
    fdr_mask = fdr_bh(stats["p_t"], alpha=0.05)
    np.save(out_dir / "fdr_mask_q05.npy", fdr_mask)
    return {
        "peak":   float(result.group_mean.max()),
        "fdr_sig": int(fdr_mask.sum()),
        "min_p":  float(stats["p_t"].min()),
    }


def main(
    model_rdm_dir: Path | None = None,
    eeg_rdm_dir:   Path | None = None,
    rsa_dir:       Path | None = None,
    out_csv:       Path | None = None,
) -> None:
    """Run the full RSA pipeline on time-collapsed model RDMs and emit a comparison CSV.

    For every temporal model in :data:`TEMPORAL_MODELS`, builds a
    frame-averaged RDM ``(n_layer, 1, 18, 18)`` and re-runs the canonical
    pipeline (per emotion).  The output CSV reports the temporal-vs-static
    peak gap so the static control can be compared to the headline numbers.
    """
    paths = get_paths()
    if model_rdm_dir is None: model_rdm_dir = paths.model_rdm_dir
    if eeg_rdm_dir   is None: eeg_rdm_dir   = paths.eeg_rdm_dir
    if rsa_dir       is None: rsa_dir       = paths.rsa_dir
    if out_csv       is None: out_csv       = paths.table_dir / "static_frame_comparison.csv"

    subj_rdms, subjects = load_subject_windowed_rdms(eeg_rdm_dir)
    rows: list[dict] = []

    for tag in TEMPORAL_MODELS:
        src = model_rdm_dir / f"{tag}.npy"
        if not src.exists():
            print(f"[miss] {src} - skip")
            continue
        temporal_rdm = np.load(src).astype(np.float32)
        static_rdm   = temporal_rdm.mean(axis=1, keepdims=True)  # (L, 1, 18, 18)
        static_tag   = f"{tag}_static"
        np.save(model_rdm_dir / f"{static_tag}.npy", static_rdm)

        out_root = rsa_dir / static_tag
        out_root.mkdir(parents=True, exist_ok=True)
        for emo_arg in EMOTIONS:
            emo = None if emo_arg == "all" else emo_arg
            res = run_pipeline(subj_rdms, static_rdm, subjects, emotion=emo)
            _write_emotion_block(out_root / emo_arg, res, subjects)
        (out_root / "manifest.json").write_text(json.dumps({"shape": list(static_rdm.shape)}, indent=2))

        temporal_peak = float(np.load(rsa_dir / tag / "all" / "group_mean.npy").max()) \
            if (rsa_dir / tag / "all" / "group_mean.npy").exists() else None
        static_peak   = float(np.load(rsa_dir / static_tag / "all" / "group_mean.npy").max())
        rows.append({
            "model_family":      tag,
            "variant":           "static (frame-averaged)",
            "static_tag":        static_tag,
            "temporal_peak_rsa": temporal_peak,
            "static_peak_rsa":   round(static_peak, 5),
            "delta_rsa":         round((temporal_peak - static_peak), 5) if temporal_peak else None,
        })

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with out_csv.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print(f"[ok] wrote {out_csv}")


if __name__ == "__main__":
    main()
