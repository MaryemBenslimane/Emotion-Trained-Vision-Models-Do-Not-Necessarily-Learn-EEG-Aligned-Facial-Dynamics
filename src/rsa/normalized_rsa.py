"""Cross-model normalized RSA summary.

For each (model, emotion), reports:
- raw peak RSA  +  NC_upper at peak window  +  normalized = raw / NC_upper
- a reliability flag based on NC_lower at the same window
- the (window, layer, modeltime) coordinate of the peak

Normalization rule: divide by NC_upper at the *peak window* (not per-window
across the full grid).  Cells where NC_upper falls below `--nc-floor` are flagged
as `unreliable=True` because the ratio there is dominated by denominator noise.

Usage::

    python normalized_rsa.py \\
        --results-dir results/rsa \\
        --out-json results/rsa/normalized_summary.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def block_peak(block_dir: Path, nc_floor: float) -> dict:
    """Read one ``<model>/<emotion>`` block and return its peak summary.

    Loads the saved RSA tensors, finds the overall argmax cell, and reports
    raw RSA, NC bounds at the peak window, normalised ratio, and reliability
    (``unreliable`` is true when ``nc_upper <= nc_floor`` or ``nc_lower <= 0``).
    """
    g = np.load(block_dir / "group_mean.npy")
    nc_upper = np.load(block_dir / "nc_upper.npy")
    nc_lower = np.load(block_dir / "nc_lower.npy")
    sem = np.load(block_dir / "group_sem.npy")
    t = np.load(block_dir / "group_t.npy")
    p = np.load(block_dir / "group_p_t.npy")

    coord = np.unravel_index(int(np.argmax(g)), g.shape)
    win = coord[0]
    raw = float(g[coord])
    nc_u = float(nc_upper[win])
    nc_l = float(nc_lower[win])
    normalized = raw / nc_u if nc_u > nc_floor else float("nan")
    return {
        "coord": [int(c) for c in coord],
        "raw_rsa": raw,
        "rsa_sem": float(sem[coord]),
        "t": float(t[coord]),
        "p_t": float(p[coord]),
        "nc_upper": nc_u,
        "nc_lower": nc_l,
        "normalized_rsa": normalized,
        "unreliable": nc_u <= nc_floor or nc_l <= 0.0,
    }


def main() -> None:
    """Iterate over every model directory and emit a JSON summary of the peaks."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path,
                        default=Path("results/rsa"),
                        help="Directory containing per-model RSA result sub-directories")
    parser.add_argument("--nc-floor", type=float, default=0.05,
                        help="NC_upper below this -> normalization flagged unreliable")
    parser.add_argument("--out-json", type=Path,
                        default=Path("results/rsa/normalized_summary.json"))
    args = parser.parse_args()

    models = sorted(p.name for p in args.results_dir.iterdir()
                    if p.is_dir() and (p / "manifest.json").exists())
    emotions = ["all", "fear", "happy", "neutral"]

    out: dict = {"nc_floor": args.nc_floor, "models": {}}
    print(f"\n{'Model':30s} {'Emo':8s} {'raw':>8s} {'NC_up':>7s} {'norm':>7s} {'NC_lo':>7s}  rel?  t      p")
    print("-" * 100)
    for tag in models:
        out["models"][tag] = {}
        for emo in emotions:
            block_dir = args.results_dir / tag / emo
            if not (block_dir / "group_mean.npy").exists():
                continue
            row = block_peak(block_dir, args.nc_floor)
            out["models"][tag][emo] = row
            norm_str = f"{row['normalized_rsa']:.3f}" if not np.isnan(row['normalized_rsa']) else "  n/a"
            rel = "OK" if not row["unreliable"] else "low"
            print(f"{tag:30s} {emo:8s} {row['raw_rsa']:+.3f}  {row['nc_upper']:.3f}  {norm_str:>7s}  "
                  f"{row['nc_lower']:+.3f}  {rel:4s}  {row['t']:+.2f}  {row['p_t']:.4g}")
        print()

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2))
    print(f"[ok] wrote {args.out_json}")


if __name__ == "__main__":
    main()
