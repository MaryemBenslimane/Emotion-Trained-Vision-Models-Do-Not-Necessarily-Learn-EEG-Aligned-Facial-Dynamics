# Reproducibility Guide


This document provides step-by-step commands to reproduce all results.

---

## 1. Environment

```bash
conda env create -f environment.yml
conda activate eeg-rsa
pip install -e .
```

---

## 2. Data

Place the following before running:

| Path | Contents |
|---|---|
| `data/eeg/windowed_rdms/` | Per-subject `<id>_windowed_rdms.npy`, shape `(n_rois, n_windows, 18, 18)` |
| `data/eeg/avg_pkl/` | Per-subject `<id>_avg.pkl` *(only needed to compute EEG RDMs from scratch)* |
| `data/videos/caer/` | CAER dataset `{train,val,test}/<emotion>/` |
| `data/videos/affectnet/` | AffectNet `{train,val}/<emotion>/` |
| `data/hdf5/` | `Slide{1..15}.h5` stimulus files |

See `data/README.md` for shapes and format details.

---

## 3. Full pipeline (one command)

```bash
python main.py --data-dir data/videos --eeg-pkl-dir data/eeg/avg_pkl
```

---

## 4. Run individual steps

```bash
python main.py --step train
python main.py --step random
python main.py --step activations
python main.py --step model_rdms
python main.py --step eeg_rdms  --eeg-pkl-dir data/eeg/avg_pkl
python main.py --step rsa
python main.py --step cv_delta
python main.py --step uncertainty
python main.py --step controls
python main.py --step individual
python main.py --step tables
```

Resume from a specific step (e.g., models already trained):
```bash
python main.py --from-step rsa
```

Skip a step:
```bash
python main.py --skip train --data-dir data/videos
```

---

## 5. Reproduce Table 2 (raw Spearman CV delta)

```bash
python -m src.analyses.cv_delta
```

The raw per-subject delta is written to
``results/rsa/raw_cv_delta_subject_inference.json`` (the source for Table 2).

---

## 6. Reproduce individual-subject summary

```bash
python -m src.analyses.individual_subject_analysis
```

---

## Approximate Compute Requirements

| Step | Hardware | Time |
|------|---------|------|
| Train CNN-2D/3D (CAER) | 1x A100 40GB | ~2h |
| Train ResNet-18/VGGFace (AffectNet) | 1x A100 40GB | ~1h |
| Train DINOv2-temporal (CAER) | 1x A100 80GB | ~3h |
| Extract Qwen-VL activations | 1x A100 80GB | ~30min |
| RSA pipeline (all models) | CPU or GPU | ~1h |
| CV delta analysis | CPU | ~30min |

---

## Notes on Random Seeds

The random-init controls use seeds **42, 7, 13, 29**.  The bootstrap and
permutation tests use seed **20260502** (set in `configs/paths.yaml`).
All results in the paper were computed with these seeds.
