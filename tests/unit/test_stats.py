"""Unit tests for the leakage statistics."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from llm_leakage.stats.leakage import (
    block_bootstrap_gap,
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


def test_block_bootstrap_gap_is_deterministic_and_brackets_gap() -> None:
    pre = [0.30, 0.32, 0.28, 0.31, 0.29, 0.33]
    post = [0.01, -0.02, 0.00, 0.03, -0.01, 0.02]
    lo1, hi1, p1 = block_bootstrap_gap(pre, post, seed=42)
    lo2, hi2, p2 = block_bootstrap_gap(pre, post, seed=42)
    assert (lo1, hi1, p1) == (lo2, hi2, p2)  # same seed => identical interval

    gap = sum(pre) / len(pre) - sum(post) / len(post)
    assert lo1 <= gap <= hi1
    assert 0.0 <= p1 <= 1.0
    # A large, consistent pre-minus-post gap is significant and excludes zero.
    assert lo1 > 0.0
    assert p1 < 0.05


def test_leakage_statistic_includes_bootstrap_fields() -> None:
    pre = [0.30, 0.32, 0.28, 0.31, 0.29]
    post = [0.01, -0.02, 0.00, 0.03, -0.01]
    result = leakage_statistic(pre, post)
    assert math.isclose(result.gap, result.ic_pre - result.ic_post)
    assert result.boot_ci_low <= result.gap <= result.boot_ci_high
    assert 0.0 <= result.boot_p_value <= 1.0
    assert result.boot_n_rep > 0
    assert result.boot_block_length > 0
