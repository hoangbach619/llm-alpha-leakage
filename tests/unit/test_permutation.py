"""The add-one estimator and the replicate count are load-bearing, so pin them."""

from __future__ import annotations

import numpy as np
import pytest

from llm_leakage.stats.permutation import N_PERMUTATIONS, permutation_p_value


def test_replicate_count_is_fixed_at_ten_thousand() -> None:
    """The count is a constant rather than a flag because an earlier version
    published artefacts generated at a value other than the documented default."""
    assert N_PERMUTATIONS == 10_000


def test_p_value_is_never_zero() -> None:
    """No finite resampling scheme can license the claim that p is exactly zero."""
    draws = np.full(1_000, -5.0)
    p = permutation_p_value(observed=1.0, draws=draws)
    assert p > 0.0
    assert p == pytest.approx(1 / 1001)


def test_matches_the_phipson_smyth_formula() -> None:
    draws = np.array([0.0, 1.0, 2.0, 3.0])
    # Two draws (2.0, 3.0) reach or exceed 2.0, so p = (1 + 2) / (1 + 4).
    assert permutation_p_value(2.0, draws) == pytest.approx(3 / 5)


def test_exceeds_the_naive_proportion() -> None:
    """The estimator is conservative relative to the uncorrected proportion,
    which is the point: it never understates the evidence against the null."""
    rng = np.random.default_rng(0)
    draws = rng.normal(size=5_000)
    observed = 3.0
    naive = float((draws >= observed).mean())
    assert permutation_p_value(observed, draws) > naive


def test_non_finite_draws_are_dropped_not_counted() -> None:
    clean = np.array([0.0, 1.0, 2.0])
    dirty = np.array([0.0, 1.0, 2.0, np.nan, np.inf])
    assert permutation_p_value(1.5, dirty) == pytest.approx(
        permutation_p_value(1.5, clean)
    )


def test_lower_tail_is_available_and_symmetric() -> None:
    draws = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    assert permutation_p_value(-1.0, draws, upper_tail=False) == pytest.approx(
        permutation_p_value(1.0, draws, upper_tail=True)
    )
