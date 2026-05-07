# Emotion-Trained Vision Models Do Not Necessarily Learn EEG-Aligned Facial Dynamics

---

## Overview

This repository contains the complete code for an EEG-based Representational
Similarity Analysis (RSA) study comparing the internal representations of
trained and randomly-initialised facial emotion recognition (FER) models with
human EEG responses to dynamic facial expressions.

**Core question.** Does training a neural network on facial emotion recognition
produce internal representations that are more similar to human brain responses
than a network with the same architecture but random weights?

**Primary statistic.** Cross-validated same-coordinate delta:

```
Δr_s = r_trained,s(c*_trained(-s)) − r_random,s(c*_trained(-s))
```

where `c* = (EEG window, model layer, model time-frame)` is selected by
leave-one-out on the N−1 training subjects, and `r_trained,s` / `r_random,s`
are the raw Spearman correlations between the model RDM and the held-out
subject's EEG RDM at that coordinate.  Group inference uses 10 000-sample
bootstrap CIs and a two-sided sign-flip permutation test.

---

## Repository structure

```
neurips2026_eeg_model_rsa_release/
├── main.py             ← single CLI driver for the entire pipeline
├── configs/            Configuration YAML files (paths, training, analysis)
├── data/               Place EEG RDMs, HDF5 stimuli, and training videos here
├── models/             Place model checkpoints here
├── src/
│   ├── utils/          Shared statistical helpers (spearman, NC, bootstrap, perm)
│   ├── data/           CAER video dataset
│   ├── training/       Model training scripts + random-init controls
│   ├── activations/    Hook-based per-layer activation extractors
│   ├── rdms/           EEG and model RDM computation
│   ├── rsa/            Canonical RSA pipeline + noise-ceiling normalisation
│   └── analyses/       cv_delta (primary) + uncertainty + nuisance controls
├── results/            Output directory for arrays, JSON, and tables
└── figures/            Output directory for figures
```

---

## Models

| Tag | Architecture | Training data |
|-----|-------------|---------------|
| `cnn2d_caer` | ResNet-18 + GRU temporal head | CAER |
| `cnn3d_caer` | Small 3D-CNN | CAER |
| `resnet18_affectnet` | ResNet-18 | AffectNet |
| `vggface_affectnet` | InceptionResnetV1 (VGGFace) | AffectNet |
| `dinov2_temporal` | DINOv2-ViT-B/14 + temporal transformer | CAER |
| `qwen_vl` | Qwen2.5-VL-7B | (pretrained, no fine-tuning) |

Random-initialisation controls (same architectures, no training) are generated
for four random seeds: **42, 7, 13, 29**.

---

## Data requirements

| Path | Contents |
|---|---|
| `data/eeg/windowed_rdms/` | Per-subject `<id>_windowed_rdms.npy`, shape `(n_rois=6, n_windows=317, 18, 18)` or `(n_windows=317, 18, 18)` |
| `data/eeg/avg_pkl/` | Per-subject `<id>_avg.pkl` files *(only needed to compute EEG RDMs from scratch)* |
| `data/hdf5/` | `Slide{1..15}.h5` stimulus files; each file has dataset `images` of shape `(18, 224, 224, 3)` uint8 |
| `data/videos/caer/{train,validation,test}/<emotion>/` | CAER training videos |
| `data/videos/affectnet/{train,val}/<emotion>/` | AffectNet training images |

See `data/README.md` for full format details.

---

## Installation

```bash
conda env create -f environment.yml
conda activate eeg-rsa
pip install -e .
```

Or pip-only:

```bash
pip install -r requirements.txt
pip install -e .
```

---

## Running the pipeline

The entire pipeline is driven by a single CLI: `main.py`.  No shell scripts.

### Run everything end-to-end

```bash
python main.py --data-dir data/videos --eeg-pkl-dir data/eeg/avg_pkl
```

### Run a single step

```bash
python main.py --step <step_name>
```

| `--step` | What it does |
|---|---|
| `train`        | Train CNN-2D, CNN-3D, ResNet-18, VGGFace, DINOv2 |
| `random`       | Generate random-init activations for all 4 seeds |
| `activations`  | Extract per-layer activations (saves `<stem>.pkl` per stimulus) |
| `model_rdms`   | Build `(n_layers, n_timepoints, 18, 18)` RDMs per model |
| `eeg_rdms`     | Compute `(n_rois, n_windows, 18, 18)` RDMs from `*_avg.pkl` |
| `rsa`          | Canonical RSA + normalised summary |
| `cv_delta`     | **Primary statistic.** LOO same-coordinate Δr |
| `uncertainty`  | Bootstrap CIs + permutation p-values, multi-seed aggregate |
| `controls`     | NC-threshold robustness, identity-partial RSA, pixel control, static-frame |
| `individual`   | Per-subject summary |
| `tables`       | Print Table 2 + individual-subject table |

### Resume from a step

```bash
python main.py --from-step rsa
```

### Skip steps

```bash
python main.py --skip train --data-dir data/videos
```

---

## Activation output format

All extractors save **one pickle file per stimulus** containing a
`dict[layer_name → ndarray]`:

```
results/activations/<model>/<stem>.pkl
```

This format is shared by `extract_cnn2d_cnn3d.py`, `extract_dinov2.py`,
`qwen_vl_model.py`, and `extract_resnet18_vggface.py` so that
`src/rdms/compute_model_rdms.py` consumes them all uniformly.


---

## Expected outputs

| File | Description |
|---|---|
| `results/activations/<model>/<stem>.pkl` | Per-stimulus, per-layer activations |
| `results/model_rdms/<model>.npy` | `(n_layers, n_timepoints, 18, 18)` model RDM |
| `results/rsa/<model>/{all,fear,happy,neutral}/subject_rsa.npy` | `(n_subj, n_window, n_layer, n_modeltime)` per-subject RSA |
| `results/rsa/<model>/{all,fear,happy,neutral}/group_mean.npy` | Group-mean RSA |
| `results/rsa/<model>/{all,fear,happy,neutral}/nc_upper.npy` | LOO upper noise ceiling, shape `(n_window,)` |
| `results/rsa/normalized_summary.json` | Peak RSA + NC per (model, emotion) |
| `results/rsa/cv_delta.json` | CV delta (normalised) per (model, emotion) |
| `results/rsa/raw_cv_delta_subject_inference.json` | **Table 2 source** — raw Spearman CV delta per subject |
| `results/rsa/delta_uncertainty.json` | Bootstrap CI + permutation p-values |
| `results/rsa/multiseed_delta.json` | Multi-seed delta aggregate |
| `results/rsa/cv_delta_robustness.json` | NC-threshold robustness |
| `results/rsa/identity_partial.json` | Identity partial-RSA control |
| `results/rsa/pixel_partial.json` | Pixel-RDM partial-RSA control |

---

## License

MIT License — see `LICENSE`.
