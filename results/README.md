# Results Directory

> **This repository accompanies an anonymous NeurIPS 2026 submission.**

This directory stores pipeline outputs. Most result files are not tracked by
git (see `.gitignore`). Only placeholder / example files are included.

---

## Expected Structure

```
results/
├── activations/          ← per-slide activation pickle files
│   ├── cnn2d_caer_slide01.pkl
│   └── ...
├── model_rdms/           ← canonical model RDMs (.npy)
│   ├── cnn2d_caer.npy              (n_layers, 15, 18, 18)
│   ├── cnn3d_caer.npy
│   ├── resnet18_affectnet.npy
│   ├── vggface_affectnet.npy
│   ├── dinov2_temporal.npy
│   ├── qwen_vl.npy
│   ├── resnet18_affectnet_random_seed42.npy
│   ├── resnet18_affectnet_random_seed7.npy
│   ├── resnet18_affectnet_random_seed13.npy
│   └── resnet18_affectnet_random_seed29.npy
├── rsa/                  ← RSA pipeline outputs
│   ├── <model>/
│   │   ├── all/
│   │   │   ├── subject_rsa.npy     (n_subj, n_window, n_layer, n_modeltime)
│   │   │   ├── group_mean.npy      (n_window, n_layer, n_modeltime)
│   │   │   ├── nc_upper.npy        (n_window,)
│   │   │   ├── group_p.npy
│   │   │   ├── group_p_fdr.npy
│   │   │   └── meta.json
│   │   ├── fear/
│   │   ├── happy/
│   │   └── neutral/
│   ├── normalized_summary.json
│   ├── cv_delta.json
│   ├── raw_cv_delta_subject_inference.json
│   ├── delta_uncertainty.json
│   ├── multiseed_delta.json
│   ├── cv_delta_robustness.json
│   ├── identity_partial.json
│   └── pixel_partial.json
└── example_outputs/      ← tracked example outputs (see below)
```

---

## File Formats

### Activation pickle files

Saved by `src/activations/extract_*.py`. Each file is a `dict` mapping
layer name to a `np.ndarray` of shape `(18, D)` where `D` is the
flattened activation dimension.

Naming convention: `<model_tag>_slide<NN>.pkl`

### Model RDMs

Shape `(n_layers, n_slides=15, 18, 18)` — correlation-distance RDMs
computed from activations across 15 stimulus frames (slides).

Random-control RDMs follow the naming:
`<model_tag>_random_seed<S>.npy`

### RSA outputs

| Array | Shape | Description |
|-------|-------|-------------|
| `subject_rsa.npy` | `(S, W, L, T)` | Per-subject raw Spearman r |
| `group_mean.npy` | `(W, L, T)` | Group-mean RSA |
| `nc_upper.npy` | `(W,)` | LOO upper noise ceiling per EEG window |
| `group_p.npy` | `(W, L, T)` | Uncorrected permutation p-values |
| `group_p_fdr.npy` | `(W, L, T)` | FDR-corrected p-values (BH) |

Dimensions: `S` = subjects, `W` = 317 EEG windows, `L` = model layers,
`T` = 15 model time-frames.

### Summary JSON files

| File | Description |
|------|-------------|
| `normalized_summary.json` | Peak NRSA and NC per (model, emotion) |
| `cv_delta.json` | Cross-validated normalised delta per (model, emotion) |
| `raw_cv_delta_subject_inference.json` | Per-subject raw Spearman delta (**Table 2 source**) |
| `delta_uncertainty.json` | Bootstrap CIs and permutation p-values |
| `multiseed_delta.json` | Multi-seed delta aggregate (seeds 42, 7, 13, 29) |
| `cv_delta_robustness.json` | NC-threshold robustness + raw RSA at CV coordinates |
| `identity_partial.json` | Partial RSA controlling for actor-identity RDM |
| `pixel_partial.json` | Partial RSA controlling for pixel-level RDM |

---

## Generating Results

```bash
# Full pipeline (steps 3–9)
bash scripts/03_extract_activations.sh
bash scripts/04_compute_model_rdms.sh
bash scripts/05_compute_eeg_rdms.sh
bash scripts/06_compute_rsa.sh
bash scripts/07_run_trained_vs_random.sh
bash scripts/08_run_subject_level_inference.sh
bash scripts/09_run_individual_subject_summary.sh
```

---

## Table 2 Reproduction

After running steps 1–7:

```bash
# All emotions
python scripts/run_table2_raw_delta.py

# Fear condition only (primary result in the paper)
python scripts/run_table2_raw_delta.py --emotion fear
```

The script reads `results/rsa/raw_cv_delta_subject_inference.json` and
prints a formatted table with columns:
`Model | Emotion | Trained_r | Random_r | Delta_r | N_pos | N_neg | N_total`
