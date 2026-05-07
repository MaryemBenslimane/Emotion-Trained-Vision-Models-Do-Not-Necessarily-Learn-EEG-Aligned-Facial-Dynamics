"""Full pipeline runner.

Runs every pipeline step in order.  Each step can also be run individually
via its --step flag, or skipped with --skip.

Steps
-----
  1  train          Train all FER models (CNN-2D, CNN-3D, ResNet-18, VGGFace, DINOv2)
  2  random         Create random-initialisation control models (4 seeds each)
  3  activations    Extract per-layer activations from all trained + random models
  4  model_rdms     Compute model RDMs  →  results/model_rdms/
  5  eeg_rdms       Compute EEG RDMs from raw averaged EEG  →  data/eeg/windowed_rdms/
  6  rsa            Compute RSA + normalized summary  →  results/rsa/
  7  cv_delta       Cross-validated Delta_paired (primary statistic)
  8  uncertainty    Bootstrap CI + permutation p-values (delta_uncertainty, multiseed)
  9  controls       Nuisance controls: identity partial RSA, pixel RDM, static-frame
 10  individual     Individual-subject analysis + CV robustness
 11  tables         Print Table 2 (raw Spearman CV delta) and individual-subject summary

Usage examples
--------------
  # Run everything
  python main.py --data-dir data/videos --eeg-pkl-dir data/eeg/avg_pkl

  # Run from step 6 onward (models already trained and RDMs already built)
  python main.py --step rsa

  # Run a single step
  python main.py --step tables

  # Skip training (checkpoints already exist)
  python main.py --skip train --data-dir data/videos --eeg-pkl-dir data/eeg/avg_pkl
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parent
CKPT = REPO_ROOT / "models" / "checkpoints"
ACT  = REPO_ROOT / "results" / "activations"
RDM  = REPO_ROOT / "results" / "model_rdms"
RSA  = REPO_ROOT / "results" / "rsa"
EEG  = REPO_ROOT / "data" / "eeg" / "windowed_rdms"

SEEDS = [42, 7, 13, 29]

TRAINED_MODELS = [
    "cnn2d_caer", "cnn3d_caer",
    "resnet18_affectnet", "vggface_affectnet",
    "dinov2_temporal", "qwen_vl",
]

RANDOM_BASE_MODELS = [
    "cnn2d_caer", "cnn3d_caer",
    "resnet18_affectnet", "vggface_affectnet",
    "dinov2_temporal",
]

ALL_STEPS = [
    "train", "random", "activations", "model_rdms",
    "eeg_rdms", "rsa", "cv_delta", "uncertainty",
    "controls", "individual", "tables",
]


def run(cmd: list[str]) -> None:
    print(f"\n$ {' '.join(str(c) for c in cmd)}")
    result = subprocess.run(cmd, cwd=REPO_ROOT)
    if result.returncode != 0:
        sys.exit(result.returncode)


def py(*args: str) -> list[str]:
    return [sys.executable, "-m", *args]


# ---------------------------------------------------------------------------
# Pipeline steps
# ---------------------------------------------------------------------------

def step_train(args: argparse.Namespace) -> None:
    data = args.data_dir
    print("\n=== Step 1: Train models ===")
    run(py("src.training.train_cnn2d_caer",
           "--data", f"{data}/caer", "--model", "cnn2d",
           "--epochs", "50", "--batch", "8", "--seed", "42",
           "--save_dir", str(CKPT)))
    run(py("src.training.train_cnn3d_caer",
           "--data", f"{data}/caer", "--model", "cnn3d",
           "--epochs", "50", "--batch", "8", "--seed", "42",
           "--save_dir", str(CKPT)))
    run(py("src.training.train_resnet18_affectnet",
           "--data-dir", f"{data}/affectnet", "--out-dir", str(CKPT),
           "--epochs", "30", "--batch-size", "64", "--lr", "1e-4", "--seed", "42"))
    run(py("src.training.train_vggface_affectnet",
           "--data-dir", f"{data}/affectnet", "--out-dir", str(CKPT),
           "--epochs", "30", "--batch-size", "32", "--lr", "1e-4", "--seed", "42"))
    run(py("src.training.train_dinov2_temporal",
           "--train_dir", f"{data}/caer/train",
           "--val_dir",   f"{data}/caer/validation",
           "--num_epochs", "30", "--batch_size", "8", "--lr", "5e-5",
           "--out_dir", str(CKPT / "dinov2")))


def step_random(_args: argparse.Namespace) -> None:
    print("\n=== Step 2: Random-initialisation controls ===")
    for seed in SEEDS:
        run(py("src.training.random_controls",
               "--models", *RANDOM_BASE_MODELS, "--seed", str(seed)))


def step_activations(_args: argparse.Namespace) -> None:
    print("\n=== Step 3: Extract activations ===")
    run(py("src.activations.extract_resnet18_vggface",
           "--model", "resnet18", "--checkpoint", str(CKPT / "resnet18_affectnet.pt")))
    run(py("src.activations.extract_resnet18_vggface",
           "--model", "vggface",  "--checkpoint", str(CKPT / "vggface_affectnet.pt")))
    run(py("src.activations.extract_cnn2d_cnn3d",
           "--model", "cnn2d", "--checkpoint", str(CKPT / "cnn2d_caer.pt")))
    run(py("src.activations.extract_cnn2d_cnn3d",
           "--model", "cnn3d", "--checkpoint", str(CKPT / "cnn3d_caer.pt")))
    run(py("src.activations.extract_dinov2",
           "--checkpoint", str(CKPT / "dinov2_temporal.pt")))
    run(py("src.activations.qwen_vl_model",
           "--metadata_csv", "data/stimuli.csv",
           "--output_dir",   str(ACT / "qwen_vl"),
           "--model_id",     "Qwen/Qwen2.5-VL-7B-Instruct",
           "--n_frames",     "16"))


def step_model_rdms(_args: argparse.Namespace) -> None:
    print("\n=== Step 4: Compute model RDMs ===")
    for model in TRAINED_MODELS:
        run(py("src.rdms.compute_model_rdms", "--model", model))
    for model in RANDOM_BASE_MODELS:
        for seed in SEEDS:
            run(py("src.rdms.compute_model_rdms", "--model", model, "--seed", str(seed)))


def step_eeg_rdms(args: argparse.Namespace) -> None:
    print("\n=== Step 5: Compute EEG RDMs ===")
    pkl_dir = args.eeg_pkl_dir
    if pkl_dir is None:
        print("[skip] --eeg-pkl-dir not provided; assuming EEG RDMs already in",
              EEG, "\n       Pass --eeg-pkl-dir to compute from raw pkl files.")
        return
    EEG.mkdir(parents=True, exist_ok=True)
    run([sys.executable, "-m", "src.rdms.compute_eeg_rdms",
         "--input_dir", pkl_dir, "--out_dir", str(EEG), "--metric", "correlation"])


def step_rsa(_args: argparse.Namespace) -> None:
    print("\n=== Step 6: Compute RSA ===")
    all_models = TRAINED_MODELS + [
        f"{m}_random_seed{s}" for m in RANDOM_BASE_MODELS for s in SEEDS
    ]
    for model in all_models:
        rdm_path = RDM / f"{model}.npy"
        if not rdm_path.exists():
            print(f"  [skip] {model}: no RDM at {rdm_path}")
            continue
        run(py("src.rsa.run_pipeline",
               "--model-rdms", str(rdm_path),
               "--model-tag",  model,
               "--eeg-dir",    str(EEG),
               "--out-dir",    str(RSA)))
    run(py("src.rsa.normalized_rsa",
           "--results-dir", str(RSA),
           "--out-json",    str(RSA / "normalized_summary.json")))


def step_cv_delta(_args: argparse.Namespace) -> None:
    print("\n=== Step 7: CV Delta (primary statistic) ===")
    run(py("src.analyses.cv_delta"))


def step_uncertainty(_args: argparse.Namespace) -> None:
    print("\n=== Step 8: Delta uncertainty + multi-seed aggregate ===")
    run(py("src.analyses.delta_uncertainty"))
    run(py("src.analyses.multiseed_aggregate_delta"))


def step_controls(_args: argparse.Namespace) -> None:
    print("\n=== Step 9: Nuisance controls ===")
    run(py("src.analyses.cv_delta_robustness"))
    run(py("src.analyses.identity_partial_rsa"))
    run(py("src.analyses.pixel_rdm_control"))
    run(py("src.analyses.static_frame_control"))


def step_individual(_args: argparse.Namespace) -> None:
    print("\n=== Step 10: Individual-subject analysis ===")
    run(py("src.analyses.individual_subject_analysis"))


def step_tables(_args: argparse.Namespace) -> None:
    print("\n=== Step 11: Tables ===")
    run(py("src.analyses.individual_subject_analysis"))


# ---------------------------------------------------------------------------
# Step dispatch
# ---------------------------------------------------------------------------

STEP_FN = {
    "train":       step_train,
    "random":      step_random,
    "activations": step_activations,
    "model_rdms":  step_model_rdms,
    "eeg_rdms":    step_eeg_rdms,
    "rsa":         step_rsa,
    "cv_delta":    step_cv_delta,
    "uncertainty": step_uncertainty,
    "controls":    step_controls,
    "individual":  step_individual,
    "tables":      step_tables,
}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="EEG-RSA full pipeline runner.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--step",
        choices=ALL_STEPS,
        default=None,
        help="Run only this single step (default: run all steps in order).",
    )
    parser.add_argument(
        "--from-step",
        choices=ALL_STEPS,
        default=None,
        dest="from_step",
        help="Start from this step and run all subsequent steps.",
    )
    parser.add_argument(
        "--skip",
        choices=ALL_STEPS,
        nargs="+",
        default=[],
        help="Skip these steps.",
    )
    parser.add_argument(
        "--data-dir",
        default="data/videos",
        help="Root directory of training videos (default: data/videos).",
    )
    parser.add_argument(
        "--eeg-pkl-dir",
        default=None,
        dest="eeg_pkl_dir",
        help="Directory of *_avg.pkl EEG files for step eeg_rdms.",
    )
    args = parser.parse_args()

    if args.step is not None:
        STEP_FN[args.step](args)
        return

    start = ALL_STEPS.index(args.from_step) if args.from_step else 0
    steps_to_run = [s for s in ALL_STEPS[start:] if s not in args.skip]

    for step in steps_to_run:
        STEP_FN[step](args)

    print("\n[done] Full pipeline complete.")


if __name__ == "__main__":
    main()
