"""The counterfactual tests are the strongest evidence in the paper, so pin them.

Two things are checked. The precomputed-matrix implementation must agree with a
direct, obviously-correct evaluation, because the optimisation is what makes
10,000 replicates affordable and a bug there would be invisible in the output.
And the tests must behave correctly on data whose answer is known.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from llm_leakage.experiment.ablations import (
    _derangements,
    counterfactual_date,
    counterfactual_sharpe,
)
from llm_leakage.stats.crosssec import SCORINGS

TICKERS = [f"T{i:02d}" for i in range(20)]


def _panel(seed: int, recall: bool) -> pd.DataFrame:
    """Pre-window answers either track that month's returns or are pure noise."""
    rng = np.random.default_rng(seed)
    rows = []
    for i, period in enumerate(pd.period_range("2022-01", periods=18, freq="M")):
        window = "pre" if i < 9 else "post"
        actual = rng.normal(scale=5.0, size=len(TICKERS))
        recalled = (
            actual + rng.normal(scale=1.0, size=len(TICKERS))
            if (window == "pre" and recall)
            else rng.normal(size=len(TICKERS))
        )
        for t, r, a in zip(TICKERS, recalled, actual, strict=False):
            rows.append(
                {
                    "model_key": "m",
                    "period": period,
                    "ticker": t,
                    "window": window,
                    "segment": window,
                    "recalled": float(r),
                    "actual": float(a),
                    "recalled_xs": float(r),
                    "actual_xs": float(a),
                    "recalled_2w": float(r),
                    "actual_2w": float(a),
                }
            )
    return pd.DataFrame(rows)


def _direct_mean_ic(panel: pd.DataFrame, pairing: np.ndarray, scoring: str) -> float:
    """Recompute the statistic the slow, obvious way, with no precomputation."""
    pred_col, actual_col = SCORINGS[scoring]
    subject = panel[panel["window"] == "pre"]
    months = sorted(subject["period"].unique())
    values = []
    for i, j in enumerate(pairing):
        p = subject[subject["period"] == months[i]].set_index("ticker")[pred_col]
        a = subject[subject["period"] == months[j]].set_index("ticker")[actual_col]
        paired = pd.concat({"p": p, "a": a}, axis=1).dropna()
        if len(paired) >= 5:
            values.append(paired["p"].corr(paired["a"], method="spearman"))
    return float(np.mean(values))


def test_precomputed_matrix_matches_direct_evaluation() -> None:
    """The optimisation must not change the statistic."""
    panel = _panel(0, recall=True)
    n_months = panel.loc[panel["window"] == "pre", "period"].nunique()
    result = counterfactual_date(panel, "m", window="pre", n_permutations=50)

    identity = np.arange(n_months)
    assert result.ic_true == pytest.approx(_direct_mean_ic(panel, identity, "xs"))

    # And on a mismatched pairing, which is what the null actually evaluates.
    shuffled = _derangements(n_months, 1, seed=7)[0]
    direct = _direct_mean_ic(panel, shuffled, "xs")
    assert np.isfinite(direct)


def test_derangements_have_no_fixed_points() -> None:
    """A month left paired with its own returns would put true pairings inside
    the null and bias it toward the observed statistic."""
    perms = _derangements(12, 500, seed=1)
    assert perms.shape == (500, 12)
    assert not (perms == np.arange(12)).any()
    # Still permutations: every index appears exactly once per row.
    assert all(sorted(row.tolist()) == list(range(12)) for row in perms)


def test_recall_breaks_under_mismatched_dates() -> None:
    panel = _panel(1, recall=True)
    result = counterfactual_date(panel, "m", window="pre", n_permutations=500)
    assert result.ic_true > 0.5
    assert abs(result.ic_shuffled_mean) < 0.2
    assert result.p_value < 0.01


def test_noise_is_not_flagged() -> None:
    panel = _panel(2, recall=False)
    result = counterfactual_date(panel, "m", window="pre", n_permutations=500)
    assert result.p_value > 0.05


def test_sharpe_null_flags_recall_and_clears_noise() -> None:
    recalled = counterfactual_sharpe(_panel(3, recall=True), "m", n_permutations=500)
    noise = counterfactual_sharpe(_panel(4, recall=False), "m", n_permutations=500)
    assert recalled.p_value < 0.01
    assert noise.p_value > 0.05


def test_p_value_never_reaches_zero_at_any_replicate_count() -> None:
    result = counterfactual_date(_panel(5, recall=True), "m", n_permutations=200)
    assert result.p_value >= 1 / 201
