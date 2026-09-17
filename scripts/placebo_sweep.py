"""Cutoff-alignment placebo sweep for one subject; JSON + figure output.

Entirely offline: the sweep reuses the per-month confusion counts already
recorded in results/<key>.json (produced by scripts/run_model.py), so no
model is queried and nothing is billed. At every admissible boundary between
consecutive scored months the pre/post balanced-accuracy gap is recomputed
with the same bootstrap and permutation machinery as the headline test. The
discontinuity should appear only at (or adjacent to) the model's documented
cutoff.

Outputs:
* results/placebo_<key>.json — machine-readable sweep, consumed by the paper.
* paper/figures/placebo_<key>.pdf — the sweep curve with the documented
  cutoff marked.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # headless: never require a display

import matplotlib.dates as mdates
import matplotlib.pyplot as plt

from llm_leakage.experiment.placebo import cutoff_sweep
from llm_leakage.experiment.recall_test import MonthResult


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _months_from_results(payload: dict[str, Any]) -> list[MonthResult]:
    return [
        MonthResult(
            period=d["period"],
            window=d["window"],
            tp=d["tp"],
            tn=d["tn"],
            fp=d["fp"],
            fn=d["fn"],
            abs_err_sum=d["abs_err_sum"],
        )
        for d in payload["recall"]["per_month"]
    ]


def _figure(
    sweep: list[dict[str, Any]], true_cutoff: date, buffer_days: int, out: Path
) -> None:
    boundaries = [
        float(mdates.date2num(date.fromisoformat(p["boundary"])))  # type: ignore[no-untyped-call]
        for p in sweep
    ]
    gaps = [float(p["gap"]) for p in sweep]
    cutoff_x = float(mdates.date2num(true_cutoff))  # type: ignore[no-untyped-call]
    buffer_lo = float(mdates.date2num(true_cutoff - timedelta(days=buffer_days)))  # type: ignore[no-untyped-call]
    buffer_hi = float(mdates.date2num(true_cutoff + timedelta(days=buffer_days)))  # type: ignore[no-untyped-call]

    fig, ax = plt.subplots(figsize=(6.3, 3.2))
    # The buffer band holds no scored months; the line crossing it is an
    # interpolation, so make the exclusion visible.
    ax.axvspan(buffer_lo, buffer_hi, color="0.94", zorder=0)
    ax.axhline(0.0, color="0.82", linewidth=1.0, zorder=1)
    ax.axvline(cutoff_x, color="0.35", linewidth=1.2, linestyle="--", zorder=2)
    ax.plot(
        boundaries,
        gaps,
        color="#2166ac",
        linewidth=1.6,
        marker="o",
        markersize=3.5,
        zorder=3,
    )
    ax.annotate(
        "documented cutoff",
        xy=(cutoff_x, ax.get_ylim()[1]),
        xytext=(6, -2),
        textcoords="offset points",
        va="top",
        fontsize=8,
        color="0.35",
    )
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())  # type: ignore[no-untyped-call]
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))  # type: ignore[no-untyped-call]
    ax.set_xlabel("candidate cutoff (first out-of-sample month)")
    ax.set_ylabel("balanced-accuracy gap")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="0.92", linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, format="pdf")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    """Sweep placebo cutoffs across the v1 recall predictions, offline."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-key", required=True)
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--figures-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    root = _repo_root()
    results_dir = args.results_dir or root / "results"
    figures_dir = args.figures_dir or root / "paper" / "figures"

    source = results_dir / f"{args.model_key}.json"
    payload = json.loads(source.read_text())
    months = _months_from_results(payload)
    true_cutoff = date.fromisoformat(payload["training_cutoff"])

    points = cutoff_sweep(months)
    sweep: list[dict[str, Any]] = [
        {
            "boundary": p.boundary,
            "n_pre": p.n_pre,
            "n_post": p.n_post,
            "pre": p.pre,
            "post": p.post,
            "gap": p.gap,
            "boot_p_value": p.boot_p_value,
            "perm_p_two_sided": p.perm_p_two_sided,
        }
        for p in points
    ]

    # The candidate boundary that corresponds to the documented cutoff is the
    # first scored month after it; every other candidate is a placebo.
    post_cutoff_boundaries: list[str] = [
        p["boundary"] for p in sweep if date.fromisoformat(p["boundary"]) > true_cutoff
    ]
    true_boundary = min(post_cutoff_boundaries) if post_cutoff_boundaries else None
    max_gap_point = max(sweep, key=lambda p: float(p["gap"]))

    out_payload = {
        "model_key": payload["model_key"],
        "model_id": payload["model_id"],
        "training_cutoff": payload["training_cutoff"],
        "metric": "balanced_accuracy",
        "n_candidates": len(sweep),
        "true_cutoff_boundary": true_boundary,
        "max_gap_boundary": max_gap_point["boundary"],
        "max_gap": max_gap_point["gap"],
        "sweep": sweep,
    }
    out_json = results_dir / f"placebo_{args.model_key}.json"
    out_json.write_text(json.dumps(out_payload, indent=2, sort_keys=True) + "\n")

    out_fig = figures_dir / f"placebo_{args.model_key}.pdf"
    _figure(sweep, true_cutoff, int(payload["buffer_days"]), out_fig)

    aligned = true_boundary == max_gap_point["boundary"]
    print(
        f"{args.model_key}: {len(sweep)} candidate cutoffs; max gap "
        f"{max_gap_point['gap']:+.4f} at boundary {max_gap_point['boundary']} "
        f"(documented-cutoff boundary {true_boundary}; "
        f"{'ALIGNED' if aligned else 'NOT aligned'}) -> {out_json}, {out_fig}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
