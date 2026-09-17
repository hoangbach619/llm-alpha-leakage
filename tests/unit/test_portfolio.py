"""The backtest is the headline number, so its construction must be exact."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from llm_leakage.stats.portfolio import (
    backtest,
    leakage_backtest,
    long_short_returns,
    rank_weights,
)

TICKERS = [f"T{i:02d}" for i in range(50)]


def test_weights_are_dollar_neutral_with_fixed_gross() -> None:
    w = rank_weights(pd.Series({t: float(i) for i, t in enumerate(TICKERS)}))
    assert w.sum() == pytest.approx(0.0, abs=1e-12)
    assert w.abs().sum() == pytest.approx(2.0)
    assert w.iloc[-1] > 0 > w.iloc[0]


def test_all_tied_scores_hold_nothing_rather_than_dividing_by_zero() -> None:
    w = rank_weights(pd.Series({t: 1.0 for t in TICKERS}))
    assert w.abs().sum() == pytest.approx(0.0)


def _panel(seed: int, leak_pre: bool) -> pd.DataFrame:
    """Pre-cutoff answers copy the realised return; post-cutoff answers are noise."""
    rng = np.random.default_rng(seed)
    rows = []
    for i, period in enumerate(pd.period_range("2022-01", periods=24, freq="M")):
        window = "pre" if i < 12 else "post"
        actual = rng.normal(scale=5.0, size=len(TICKERS))
        if window == "pre" and leak_pre:
            recalled = actual + rng.normal(scale=0.5, size=len(TICKERS))
        else:
            recalled = rng.normal(size=len(TICKERS))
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


def test_perfect_recall_earns_a_large_sharpe_and_noise_earns_none() -> None:
    """A noise signal on a short sample is not reliably flat — with 50 names and
    12 months a random book has a null Sharpe SD near 0.9 — so the assertion is
    on the gap and its bootstrap, never on an absolute post-window threshold."""
    result = leakage_backtest(_panel(0, leak_pre=True), "m", scoring="raw")
    assert result.pre.sharpe > 3.0
    assert result.sharpe_gap > 2.0
    assert result.mean_gap_p_value < 0.05


def test_no_leakage_gives_no_gap() -> None:
    result = leakage_backtest(_panel(1, leak_pre=False), "m", scoring="raw")
    assert result.mean_gap_p_value > 0.05


def test_ranking_is_invariant_to_a_within_month_shift() -> None:
    """Demeaning inside a month is monotone, so it cannot change the book."""
    panel = _panel(2, leak_pre=True)
    shifted = panel.copy()
    shifted["recalled"] = shifted["recalled"] + shifted["period"].astype(str).map(
        {p: i * 3.0 for i, p in enumerate(sorted(set(shifted["period"].astype(str))))}
    )
    np.testing.assert_allclose(
        long_short_returns(panel, "raw").to_numpy(),
        long_short_returns(shifted, "raw").to_numpy(),
    )


def test_sharpe_and_drawdown_match_hand_computation() -> None:
    returns = pd.Series(
        [1.0, -2.0, 3.0, 0.5], index=pd.period_range("2022-01", periods=4, freq="M")
    )
    r = backtest(returns, "m", "pre", "raw")
    assert r.sharpe == pytest.approx(returns.mean() / returns.std(ddof=1) * np.sqrt(12))
    assert r.hit_rate == pytest.approx(0.75)
    assert r.max_drawdown_pct == pytest.approx(-2.0, abs=1e-9)
