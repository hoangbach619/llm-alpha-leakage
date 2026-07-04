"""Cutoff-alignment placebo sweep over the scored recall months.

The identification claim of the benchmark is that the recall gap sits at the
model's documented training cutoff, not merely somewhere in the sample. This
module tests that directly and cheaply, reusing cached predictions: sweep every
candidate boundary between consecutive scored months, recompute the pre/post
gap at each, and check that the discontinuity appears only at (or adjacent to)
the true cutoff. A gap driven by regime change or a general "older data is
easier" effect would move or smear across candidates; a memorisation step
should not.

Each candidate split reuses the exact inference machinery of the true split —
pooled metric, moving-block bootstrap and within-month permutation — so the
sweep is a family of placebo replications of the headline test, not a separate
statistic.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from llm_leakage.config import SEED
from llm_leakage.experiment.recall_test import (
    MonthResult,
    compare_windows,
    permutation_pvalue,
)

# A split needs enough months on each side for the block bootstrap and the
# pooled metric to be meaningful; six keeps every candidate at two block
# lengths minimum per side.
_MIN_MONTHS_PER_SIDE = 6

# The sweep is a diagnostic curve of ~40 replications, so it uses the library
# default of 10,000 permutation draws per point rather than the 50,000 used
# for the single headline test.
_SWEEP_N_PERM = 10_000


@dataclass(frozen=True)
class SweepPoint:
    """The pre/post comparison at one candidate cutoff boundary."""

    boundary: str  # ISO date: first day of the first post-candidate month
    n_pre: int
    n_post: int
    pre: float
    post: float
    gap: float  # pre - post at this candidate split
    boot_p_value: float  # two-sided block-bootstrap p for gap == 0
    perm_p_two_sided: float  # within-month permutation, two-sided


def cutoff_sweep(
    months: list[MonthResult],
    *,
    metric: str = "balanced_accuracy",
    min_months_per_side: int = _MIN_MONTHS_PER_SIDE,
    n_perm: int = _SWEEP_N_PERM,
    seed: int = SEED,
) -> list[SweepPoint]:
    """Recompute the pre/post gap at every admissible candidate boundary.

    ``months`` are the scored months of one subject (any window labels; the
    sweep reassigns them). Candidates are the boundaries between consecutive
    scored months with at least ``min_months_per_side`` months on each side.
    Each point is seeded independently with the global seed, so the sweep is
    deterministic and insensitive to candidate order.
    """
    if min_months_per_side < 1:
        raise ValueError("min_months_per_side must be at least 1")
    ordered = sorted(months, key=lambda m: pd.Period(m.period, freq="M"))
    n = len(ordered)
    if n < 2 * min_months_per_side:
        raise ValueError(
            f"{n} scored months cannot support a sweep with "
            f"{min_months_per_side} months per side"
        )

    points: list[SweepPoint] = []
    for i in range(min_months_per_side, n - min_months_per_side + 1):
        pre, post = ordered[:i], ordered[i:]
        boundary = pd.Period(post[0].period, freq="M").start_time.date()
        comparison = compare_windows(metric, pre, post, seed=seed)
        _, _, perm_p_two = permutation_pvalue(
            pre, post, metric, scheme="month", n_perm=n_perm, seed=seed
        )
        points.append(
            SweepPoint(
                boundary=boundary.isoformat(),
                n_pre=len(pre),
                n_post=len(post),
                pre=comparison.pre,
                post=comparison.post,
                gap=comparison.gap,
                boot_p_value=comparison.boot_p_value,
                perm_p_two_sided=perm_p_two,
            )
        )
    return points
