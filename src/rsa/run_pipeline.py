"""Run the RSA pipeline for all (model, emotion) combinations.

Usage
-----
    python -m src.rsa.run_pipeline [options]

Options
-------
--model     one model tag, or 'all' (default)
--emotion   one emotion (all | fear | happy | neutral), or 'all' (default)
--out-dir   override output root (default: results/rsa from paths.yaml)
--eeg-dir   override EEG directory  (default: data/eeg/windowed_rdms)
--rdm-dir   override model-RDM dir  (default: results/model_rdms)
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from src.utils.paths import get_paths
from src.rsa.rsa_pipeline import run_pipeline, RSAResult

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ALL_MODELS = [
    "cnn2d_caer",
    "cnn3d_caer",
    "resnet18_affectnet",
    "vggface_affectnet",
    "dinov2_temporal",
    "qwen_vl",
]

ALL_EMOTIONS = ["all", "fear", "happy", "neutral"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _save_result(result: RSAResult, out_dir: Path) -> None:
    """Persist an :class:`~src.rsa.rsa_pipeline.RSAResult` to *out_dir*.

    Writes ``subject_rsa.npy``, ``group_mean.npy``, ``nc_upper.npy``, and
    optional ``group_p`` / ``group_p_fdr`` arrays plus a ``meta.json`` with
    the run-level metadata.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    np.save(out_dir / "subject_rsa.npy", result.subject_rsa)
    np.save(out_dir / "group_mean.npy", result.group_mean)
    np.save(out_dir / "nc_upper.npy", result.nc_upper)

    if result.group_p is not None:
        np.save(out_dir / "group_p.npy", result.group_p)
    if result.group_p_fdr is not None:
        np.save(out_dir / "group_p_fdr.npy", result.group_p_fdr)

    meta = {
        "model_tag": result.model_tag,
        "emotion": result.emotion,
        "n_subjects": result.n_subjects,
        "n_windows": result.n_windows,
        "n_layers": result.n_layers,
        "n_model_times": result.n_model_times,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    log.info("Saved RSA result to %s", out_dir)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    """CLI entry point: run RSA for the requested ``(model, emotion)`` combinations."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="Run RSA pipeline for (model, emotion) combinations."
    )
    parser.add_argument(
        "--model",
        default="all",
        help="Model tag or 'all' (default: all)",
    )
    parser.add_argument(
        "--emotion",
        default="all",
        choices=ALL_EMOTIONS + ["all"],
        help="Emotion subset or 'all' (default: all)",
    )
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--eeg-dir", type=Path, default=None)
    parser.add_argument("--rdm-dir", type=Path, default=None)
    args = parser.parse_args()

    paths = get_paths()

    eeg_dir: Path = args.eeg_dir or paths.eeg_rdm_dir
    rdm_dir: Path = args.rdm_dir or paths.model_rdm_dir
    out_root: Path = args.out_dir or paths.rsa_dir

    models = ALL_MODELS if args.model == "all" else [args.model]
    emotions = ALL_EMOTIONS if args.emotion == "all" else [args.emotion]

    for model_tag in models:
        rdm_path = rdm_dir / f"{model_tag}.npy"
        if not rdm_path.exists():
            log.warning("Model RDM not found, skipping: %s", rdm_path)
            continue

        model_rdm = np.load(rdm_path)  # (n_layers, n_slides, 18, 18)

        for emotion in emotions:
            log.info("Running RSA: model=%s  emotion=%s", model_tag, emotion)
            try:
                result = run_pipeline(
                    eeg_rdm_dir=eeg_dir,
                    model_rdm=model_rdm,
                    model_tag=model_tag,
                    emotion=emotion,
                )
            except Exception as exc:
                log.error(
                    "Pipeline failed for %s / %s: %s", model_tag, emotion, exc
                )
                continue

            out_dir = out_root / model_tag / emotion
            _save_result(result, out_dir)

    log.info("RSA pipeline complete.")


if __name__ == "__main__":
    main()
