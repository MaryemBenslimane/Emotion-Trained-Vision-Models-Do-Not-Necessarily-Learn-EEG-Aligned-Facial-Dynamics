# Figures Directory

> **This repository accompanies an anonymous NeurIPS 2026 submission.**

This directory stores generated figures. Figure files (PNG, PDF, SVG) are not
tracked by git (see `.gitignore`).

---

## Expected Structure

```
figures/
├── fig1_rsa_timecourse/
│   ├── cnn2d_caer_all.pdf
│   ├── cnn2d_caer_fear.pdf
│   └── ...
├── fig2_cv_delta/
│   ├── delta_bar_all_emotions.pdf
│   └── delta_bar_fear.pdf
├── fig3_noise_ceiling/
│   └── nc_comparison.pdf
├── fig4_robustness/
│   └── nc_threshold_sweep.pdf
└── fig5_individual_subjects/
    └── subject_delta_scatter.pdf
```

---

## Generating Figures

```bash
bash scripts/11_make_figures.sh
```

Individual figure scripts are in `src/` (not yet separated into standalone
plotting modules in this release). See `scripts/11_make_figures.sh` for the
full list of commands.
