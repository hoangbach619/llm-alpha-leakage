"""Unit tests for the cutoff-alignment placebo sweep."""

from __future__ import annotations

from datetime import date

import pytest

from llm_leakage.experiment.placebo import cutoff_sweep
from llm_leakage.experiment.recall_test import MonthResult


def _month(period: str, window: str, correct: int, wrong: int) -> MonthResult:
    # Balanced up/down actuals so balanced accuracy is (tp+tn)/(2*half) exactly:
    # `correct` split evenly between tp and tn, `wrong` between fp and fn.
    tp, tn = correct // 2, correct - correct // 2
    fp, fn = wrong // 2, wrong - wrong // 2
    return MonthResult(period, window, tp, tn, fp, fn, abs_err_sum=0.0)


def _step_series(step_at: int, n: int = 24) -> list[MonthResult]:
    """Months with high accuracy before index `step_at` and chance after."""
    months = []
    for i in range(n):
        year, month = 2021 + (i // 12), (i % 12) + 1
        period = f"{year}-{month:02d}"
        if i < step_at:
            months.append(_month(period, "pre", correct=40, wrong=10))
        else:
            months.append(_month(period, "post", correct=25, wrong=25))
    return months


def test_sweep_locates_the_step() -> None:
    step_at = 12
    points = cutoff_sweep(_step_series(step_at), min_months_per_side=6)
    best = max(points, key=lambda p: p.gap)
    # The maximal gap must sit exactly at the true step boundary.
    assert best.boundary == date(2022, 1, 1).isoformat()
    assert best.gap == pytest.approx(0.8 - 0.5)


def test_sweep_is_flat_when_there_is_no_step() -> None:
    months = _step_series(0)  # all months at chance
    points = cutoff_sweep(months, min_months_per_side=6)
    assert all(abs(p.gap) < 1e-12 for p in points)


def test_sweep_respects_min_months_per_side() -> None:
    months = _step_series(12)
    points = cutoff_sweep(months, min_months_per_side=8)
    assert all(p.n_pre >= 8 and p.n_post >= 8 for p in points)
    assert len(points) == 24 - 2 * 8 + 1


def test_sweep_orders_months_before_splitting() -> None:
    months = _step_series(12)
    shuffled = months[::-1]
    ordered_points = cutoff_sweep(months, min_months_per_side=6)
    shuffled_points = cutoff_sweep(shuffled, min_months_per_side=6)
    assert [p.boundary for p in ordered_points] == [p.boundary for p in shuffled_points]
    assert [p.gap for p in ordered_points] == [p.gap for p in shuffled_points]


def test_too_few_months_raises() -> None:
    with pytest.raises(ValueError, match="cannot support"):
        cutoff_sweep(_step_series(4, n=8), min_months_per_side=6)
