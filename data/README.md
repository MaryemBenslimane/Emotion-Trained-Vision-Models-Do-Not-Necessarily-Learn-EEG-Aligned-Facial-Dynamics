# Data Directory


This directory should contain the EEG and stimulus data required to run the
analysis pipeline. **Data files are not included in this repository** and are
not tracked by git (see `.gitignore`).

---

## Expected Structure

```
data/
├── eeg/
│   └── windowed_rdms/         ← per-subject EEG RDM files
│       ├── <subject_id>_windowed_rdms.npy
│       └── ...
├── hdf5/                      ← stimulus frame images
│   ├── Slide1.h5
│   ├── Slide2.h5
│   └── ...  (up to Slide15.h5)
└── videos/                    ← training videos (optional; only for model training)
    ├── caer/
    │   ├── train/
    │   │   ├── fear/
    │   │   ├── happy/
    │   │   └── neutral/
    │   ├── val/
    │   └── test/
    └── affectnet/
        ├── train/
        └── val/
```

---

## EEG Windowed RDMs

### Format
Per-subject `.npy` files with naming convention:
`<subject_id>_windowed_rdms.npy`

### Accepted shapes
- `(n_rois=6, n_windows=317, 18, 18)` — ROI-specific RDMs; automatically
  averaged over the ROI axis at load time.
- `(n_windows=317, 18, 18)` — pre-averaged over ROIs.

### Parameters
| Parameter | Value | Description |
|-----------|-------|-------------|
| `n_stimuli` | 18 | Number of stimuli (6 actors × 3 emotions) |
| `n_windows` | 317 | Number of EEG time windows |
| `n_rois` | 6 | Number of EEG regions of interest |
| Window size | 50 ms | Duration of each EEG window |


## Stimulus HDF5 Files

### Format
15 files: `Slide1.h5` … `Slide15.h5`

Each file contains one uniformly-sampled temporal frame for all 18 stimuli:

| HDF5 dataset | Shape | Dtype |
|-------------|-------|-------|
| `images` | `(18, 224, 224, 3)` | `uint8` |

The 15 slides correspond to 15 uniformly-sampled frames across the duration
of each stimulus video.

---

## Training Videos (Optional)

Required only if you want to re-train the FER models from scratch.

### CAER dataset
Download from [https://caer-dataset.github.io/](https://caer-dataset.github.io/)
and organise as:
```
data/videos/caer/{train,val,test}/<emotion_class>/video_file.{avi,mp4}
```
Where `<emotion_class>` is one of: `fear`, `happy`, `neutral`.

### AffectNet dataset
Download from [http://mohammadmahoor.com/affectnet/](http://mohammadmahoor.com/affectnet/)
and organise as:
```
data/videos/affectnet/{train,val}/<emotion_class>/image.jpg
```

