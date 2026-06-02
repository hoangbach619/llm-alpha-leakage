"""Unit tests for the leakage statistics."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from llm_leakage.stats.leakage import (
    information_coefficient,
    leakage_statistic,
    welch_t,
)


def test_information_coefficient_perfect_rank() -> None:
    # Monotone signal vs return => Spearman IC of exactly 1.
    signal = pd.Series({"A": 1.0, "B": 2.0, "C": 3.0, "D": 4.0, "E": 5.0})
    fwd = pd.Series({"A": 0.1, "B": 0.2, "C": 0.3, "D": 0.4, "E": 0.5})
    assert information_coefficient(signal, fwd) == pytest.approx(1.0)


def test_information_coefficient_inverted_rank() -> None:
    signal = pd.Series({"A": 1.0, "B": 2.0, "C": 3.0, "D": 4.0, "E": 5.0})
    fwd = pd.Series({"A": 0.5, "B": 0.4, "C": 0.3, "D": 0.2, "E": 0.1})
    assert information_coefficient(signal, fwd) == pytest.approx(-1.0)


def test_information_coefficient_too_few_names_is_nan() -> None:
    signal = pd.Series({"A": 1.0, "B": 2.0})
    fwd = pd.Series({"A": 0.1, "B": 0.2})
    assert math.isnan(information_coefficient(signal, fwd))


def test_information_coefficient_drops_unaligned() -> None:
    # Only 5 names overlap; extras on either side must not break alignment.
    signal = pd.Series({"A": 1.0, "B": 2.0, "C": 3.0, "D": 4.0, "E": 5.0, "Z": 9.0})
    fwd = pd.Series({"A": 0.1, "B": 0.2, "C": 0.3, "D": 0.4, "E": 0.5, "Q": 0.9})
    assert information_coefficient(signal, fwd) == pytest.approx(1.0)


def test_welch_t_positive_when_pre_exceeds_post() -> None:
    pre = [0.30, 0.32, 0.28, 0.31, 0.29]
    post = [0.01, -0.02, 0.00, 0.03, -0.01]
    tstat, pval = welch_t(pre, post)
    assert tstat > 0
    assert 0.0 <= pval <= 1.0


def test_leakage_statistic_reports_means_and_counts() -> None:
    pre = [0.30, 0.32, float("nan"), 0.28]  # NaN must be dropped, not counted
    post = [0.01, -0.02, 0.00]
    result = leakage_statistic(pre, post)
    assert result.n_pre == 3
    assert result.n_post == 3
    assert result.ic_pre > result.ic_post
    assert math.isclose(result.ic_pre, (0.30 + 0.32 + 0.28) / 3)
