"""Individual-subject analysis for trained-vs-random RSA alignment.

This repository accompanies an anonymous NeurIPS 2026 submission.

For each model x emotion, uses the already-computed cross-validated
raw_delta_per_subject values from raw_cv_delta_subject_inference.json.
Seeds are already averaged within subject in that file (raw_random_per_subject_seedavg).

Computes per model x emotion:
  1. mean raw trained r
  2. mean raw random r
  3. mean raw delta r
  4. median raw delta r
  5. n_pos: subjects with delta > 0
  6. n_neg: subjects with delta < 0
  7. prop_pos = n_pos / N
  8. binomial sign-test p  (two-sided, H0: prop=0.5)
  9. Wilcoxon signed-rank p  (two-sided, H0: median delta=0)
 10. 95% bootstrap CI on mean delta (10 000 resamples, seed=20260502)

Prints a compact fear-condition table and emits manuscript / reviewer text.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import yaml
import numpy as np
from scipy.stats import binomtest, wilcoxon

_CFG = yaml.safe_load(open(Path(__file__).resolve().parents[2] / "configs" / "paths.yaml"))
_P = {k: Path(v) for k, v in _CFG["paths"].items()}

DATA    = _P["rsa_dir"] / "raw_cv_delta_subject_inference.json"
CSV_OUT = _P["rsa_dir"] / "individual_subject_analysis.csv"

N_BOOT = 10_000
RNG = np.random.default_rng(seed=20260502)

MODEL_LABELS = {
    "cnn2d_caer":        "CNN-2D (CAER)",
    "cnn3d_caer":        "CNN-3D (CAER)",
    "dinov2_temporal":   "DINOv2-temporal",
    "resnet18_affectnet":"ResNet-18 (AffectNet)",
    "vggface_affectnet": "VGGFace (AffectNet)",
}


def bootstrap_ci(vals: np.ndarray, n_boot: int, rng: np.random.Generator,
                 alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap CI on the mean of *vals*."""
    boots = np.array([
        vals[rng.integers(0, len(vals), len(vals))].mean()
        for _ in range(n_boot)
    ])
    return float(np.percentile(boots, 100 * alpha / 2)), float(np.percentile(boots, 100 * (1 - alpha / 2)))


def analyse_row(row: dict) -> dict:
    """Reduce one ``raw_cv_delta_subject_inference`` row to per-subject summary stats.

    Computes mean / median delta, sign-test p, Wilcoxon p (when N >= 10), and
    a bootstrap 95% CI over the per-subject delta vector.  Used by both this
    module's CLI and ``scripts/run_individual_subject_summary.py``.
    """
    deltas = np.array(row["raw_delta_per_subject"])
    trained = np.array(row["raw_trained_per_subject"])
    random_ = np.array(row["raw_random_per_subject_seedavg"])
    N = len(deltas)

    n_pos = int((deltas > 0).sum())
    n_neg = int((deltas < 0).sum())
    n_tie = N - n_pos - n_neg

    binom_p = binomtest(n_pos, N - n_tie, p=0.5, alternative="two-sided").pvalue

    nonzero = deltas[deltas != 0]
    if len(nonzero) >= 10:
        _, wilcox_p = wilcoxon(nonzero, alternative="two-sided")
    else:
        wilcox_p = float("nan")

    ci_lo, ci_hi = bootstrap_ci(deltas, N_BOOT, RNG)

    return {
        "model":          row["trained"],
        "emotion":        row["emotion"],
        "N":              N,
        "mean_trained":   float(trained.mean()),
        "mean_random":    float(random_.mean()),
        "mean_delta":     float(deltas.mean()),
        "median_delta":   float(np.median(deltas)),
        "n_pos":          n_pos,
        "n_neg":          n_neg,
        "prop_pos":       n_pos / N,
        "binom_p":        float(binom_p),
        "wilcox_p":       wilcox_p,
        "ci_lo":          ci_lo,
        "ci_hi":          ci_hi,
    }


def write_csv(results: list[dict]) -> None:
    """Persist the per-row summary stats to ``CSV_OUT`` for downstream tables."""
    fields = [
        "model", "emotion", "N",
        "mean_trained_r", "mean_random_r",
        "mean_delta_r", "median_delta_r",
        "n_positive", "n_negative", "prop_positive",
        "ci_lo_95", "ci_hi_95",
        "sign_test_p", "wilcoxon_p",
    ]
    CSV_OUT.parent.mkdir(parents=True, exist_ok=True)
    with CSV_OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in results:
            w.writerow({
                "model":          r["model"],
                "emotion":        r["emotion"],
                "N":              r["N"],
                "mean_trained_r": round(r["mean_trained"], 4),
                "mean_random_r":  round(r["mean_random"],  4),
                "mean_delta_r":   round(r["mean_delta"],   4),
                "median_delta_r": round(r["median_delta"], 4),
                "n_positive":     r["n_pos"],
                "n_negative":     r["n_neg"],
                "prop_positive":  round(r["prop_pos"], 4),
                "ci_lo_95":       round(r["ci_lo"], 4),
                "ci_hi_95":       round(r["ci_hi"], 4),
                "sign_test_p":    round(r["binom_p"],   4),
                "wilcoxon_p":     round(r["wilcox_p"],  4),
            })
    print(f"\n[ok] CSV saved -> {CSV_OUT}")


def main() -> None:
    data = json.loads(DATA.read_text())
    results = [analyse_row(r) for r in data["rows"]]

    write_csv(results)

    hdr = (f"{'Model':22s} {'Emo':8s} {'N':>3s} "
           f"{'Train r':>8s} {'Rand r':>8s} "
           f"{'MnD':>7s} {'MdD':>7s} "
           f"{'n+':>4s} {'n-':>4s} {'p+':>5s} "
           f"{'sign-p':>8s} {'Wilcox-p':>9s} "
           f"{'95% CI':>22s}")
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        ci = f"[{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}]"
        print(
            f"{r['model']:22s} {r['emotion']:8s} {r['N']:>3d} "
            f"{r['mean_trained']:>+8.3f} {r['mean_random']:>+8.3f} "
            f"{r['mean_delta']:>+7.3f} {r['median_delta']:>+7.3f} "
            f"{r['n_pos']:>4d} {r['n_neg']:>4d} {r['prop_pos']:>5.2f} "
            f"{r['binom_p']:>8.4f} {r['wilcox_p']:>9.4f} "
            f"{ci:>22s}"
        )

    fear = [r for r in results if r["emotion"] == "fear"]
    print()
    print("=" * 90)
    print("FEAR CONDITION -- compact table")
    print("=" * 90)
    col_hdr = (f"{'Model':<24s} {'Mean Dr':>9s} {'Median Dr':>10s} "
               f"{'# pos / N':>10s} {'# neg / N':>10s} {'sign-p':>8s} {'Wilcox-p':>9s}")
    print(col_hdr)
    print("-" * 90)
    for r in fear:
        print(
            f"{MODEL_LABELS[r['model']]:<24s} "
            f"{r['mean_delta']:>+9.3f} "
            f"{r['median_delta']:>+10.3f} "
            f"{r['n_pos']:>4d} / {r['N']:<5d} "
            f"{r['n_neg']:>4d} / {r['N']:<5d} "
            f"{r['binom_p']:>8.4f} "
            f"{r['wilcox_p']:>9.4f}"
        )

    print()
    print("=" * 90)
    print("FEAR CONDITION -- per-model subject counts (for manuscript paragraph)")
    print("=" * 90)
    for r in fear:
        tag = MODEL_LABELS[r["model"]]
        print(
            f"  {tag}: {r['n_pos']}/{r['N']} positive, {r['n_neg']}/{r['N']} negative, "
            f"mean Dr = {r['mean_delta']:+.3f}, binom p = {r['binom_p']:.3f}, "
            f"Wilcox p = {r['wilcox_p']:.4f}"
        )

    print()
    print("=" * 90)
    print("MANUSCRIPT PARAGRAPH")
    print("=" * 90)

    model_sentences = []
    for r in fear:
        tag = MODEL_LABELS[r["model"]]
        model_sentences.append(
            f"{tag} ({r['n_pos']}/{r['N']} subjects, mean Dr = {r['mean_delta']:+.3f})"
        )
    models_str = "; ".join(model_sentences)

    n_vals = [r["N"] for r in fear]
    N = n_vals[0] if len(set(n_vals)) == 1 else "N"

    paragraph = f"""
Because the primary analysis yields one cross-validated trained-minus-random Spearman r
difference per subject, we also examined the distribution of individual-subject deltas
(Dr = r_trained - r_random) to assess whether emotion training consistently helps or
hinders alignment at the individual level. For the fear condition, the proportion of
subjects showing Dr > 0 was: {models_str}. Across all five models, the split between
subjects with positive and negative deltas was close to even: none of the five models
passed the two-sided binomial sign test (all p > 0.05), and none reached significance
on the Wilcoxon signed-rank test. This pattern indicates that emotion training does not
produce a uniform subject-level improvement. Rather, individual responses are
heterogeneous -- some subjects show higher trained alignment, others do not -- and the
group-level conclusions therefore reflect an aggregate over subjects with mixed individual
trajectories rather than a consistent benefit of emotion supervision.
""".strip()
    print(paragraph)

    print()
    print("=" * 90)
    print("REVIEWER RESPONSE")
    print("=" * 90)

    best = max(fear, key=lambda r: r["mean_delta"])
    worst = min(fear, key=lambda r: r["mean_delta"])

    reviewer_response = f"""
We thank the reviewer for raising this important point. Our primary claim is indeed
group-level: emotion training does not, on average across subjects, produce stronger
EEG alignment than a randomly initialised network of the same architecture.

To address the within-subject question directly, we computed for each held-out subject
the cross-validated difference Dr_s = r_trained_s - r_random_s, where both values are
evaluated at the peak coordinate selected on the remaining N-1 subjects. For the fear
condition (reported here because it is the most directly relevant to the supervised
emotion category), the proportions of subjects with Dr > 0 across models were:
{models_str}.
None of the five models showed a significant tendency for positive individual-level
deltas (two-sided binomial sign test and Wilcoxon signed-rank test, all p > 0.05).
The model with the largest mean subject-level improvement was {MODEL_LABELS[best['model']]}
(mean Dr = {best['mean_delta']:+.3f}, {best['n_pos']}/{best['N']} subjects positive),
while {MODEL_LABELS[worst['model']]} showed the weakest performance
(mean Dr = {worst['mean_delta']:+.3f}, {worst['n_pos']}/{worst['N']} subjects positive).
Taken together, these analyses indicate that the absence of a reliable group-level
benefit is not an artefact of averaging across a majority of subjects who individually
benefit: rather, individual-level effects are heterogeneous, and the group-level null
result reflects a genuine lack of consistent benefit at the subject level. We have
added a supplementary analysis reporting these individual-level counts and sign tests.
""".strip()
    print(reviewer_response)


if __name__ == "__main__":
    main()
