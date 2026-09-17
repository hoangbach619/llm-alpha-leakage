"""Leakage in the units a practitioner actually reads: a backtest.

An information coefficient is the right statistic but the wrong currency. The
claim that matters is not "IC falls by 0.19 across the cutoff" but "the same
signal, backtested the way anyone would backtest it, shows Sharpe 2 inside the
training window and nothing outside it". This module builds that backtest.

Construction is deliberately the dullest, most standard one available, so the
result cannot be blamed on portfolio engineering: rank-weight the cross-section,
centre the weights to zero net exposure, scale to constant gross exposure, hold
one month, rebalance. No optimiser, no shrinkage, no leverage target, no costs.
Costs are omitted on purpose — including them would only *reduce* the in-window
Sharpe and the point is that the in-window Sharpe is spurious to begin with.

The headline contrast is ``sharpe_pre`` against ``sharpe_post``. Under the null
that the model forecasts rather than remembers, they should be equal.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from llm_leakage.stats.bootstrap import gap_bootstrap
from llm_leakage.stats.crosssec import SCORINGS

_MONTHS_PER_YEAR = 12
_MIN_CROSS_SECTION = 5

# Gross exposure of the book: 1.0 long + 1.0 short. Fixed, so the reported
# Sharpe is a property of the signal and not of a leverage choice.
_GROSS_EXPOSURE = 2.0


@dataclass(frozen=True)
class BacktestResult:
    """One window's realised performance for the rank-weighted long-short book."""

    model_key: str
    window: str
    scoring: str
    n_months: int
    mean_monthly_pct: float
    vol_monthly_pct: float
    ann_return_pct: float
    sharpe: float  # annualised, zero risk-free (a dollar-neutral book funds itself)
    sharpe_se: float  # Lo (2002) iid standard error, annualised
    hit_rate: float  # fraction of months with a positive return
    max_drawdown_pct: float


@dataclass(frozen=True)
class LeakageBacktest:
    """The pre/post backtest contrast and inference on the return gap."""

    model_key: str
    scoring: str
    pre: BacktestResult
    post: BacktestResult
    sharpe_gap: float
    mean_gap_pct: float
    mean_gap_ci_low: float
    mean_gap_ci_high: float
    mean_gap_p_value: float


def rank_weights(scores: pd.Series) -> pd.Series:
    """Dollar-neutral, constant-gross rank weights for one month's cross-section.

    Ranking rather than using the recalled magnitudes directly: the magnitudes
    are the model's invented percentages and their scale carries no meaning, so
    only the ordering is taken seriously. Centring the ranks gives exactly zero
    net exposure, and the rescale fixes gross exposure at 2.0.
    """
    ranks = scores.rank()
    centred = ranks - ranks.mean()
    gross = centred.abs().sum()
    if gross == 0:  # every score tied — hold nothing rather than divide by zero
        return centred * 0.0
    return centred / gross * _GROSS_EXPOSURE


def long_short_returns(frame: pd.DataFrame, scoring: str = "raw") -> pd.Series:
    """Monthly return of the rank-weighted book, in percent, indexed by period.

    The signal is always ranked *within the month*, so the raw and month-demeaned
    scorings give identical weights — demeaning is a monotone shift inside a
    month. ``scoring`` therefore selects which realised return the book is paid
    on, which is the meaningful choice: ``raw`` pays the actual return (what a
    real book earns) and ``2w`` pays the name-demeaned residual.
    """
    pred_col, actual_col = SCORINGS[scoring]
    out: dict[pd.Period, float] = {}
    for period, group in frame.groupby("period", observed=True):
        paired = group[[pred_col, actual_col]].dropna()
        if len(paired) < _MIN_CROSS_SECTION:
            continue
        weights = rank_weights(paired[pred_col])
        out[period] = float((weights * paired[actual_col]).sum())
    return pd.Series(out, dtype=float).sort_index()


def _max_drawdown_pct(returns: pd.Series) -> float:
    """Worst peak-to-trough decline of the compounded equity curve, in percent."""
    if returns.empty:
        return float("nan")
    equity = (1.0 + returns / 100.0).cumprod()
    return float((equity / equity.cummax() - 1.0).min() * 100.0)


def backtest(
    returns: pd.Series, model_key: str, window: str, scoring: str
) -> BacktestResult:
    """Summarise a monthly return series as a practitioner would report it."""
    n = int(len(returns))
    mean = float(returns.mean()) if n else float("nan")
    vol = float(returns.std(ddof=1)) if n > 1 else float("nan")
    sharpe = (
        float(mean / vol * np.sqrt(_MONTHS_PER_YEAR))
        if vol and vol > 0
        else float("nan")
    )

    # Lo (2002): under iid returns, SE(SR_monthly) = sqrt((1 + SR^2/2) / n).
    # Annualising multiplies both the estimate and its SE by sqrt(12).
    sr_m = sharpe / np.sqrt(_MONTHS_PER_YEAR) if np.isfinite(sharpe) else float("nan")
    se = (
        float(np.sqrt((1.0 + 0.5 * sr_m**2) / n) * np.sqrt(_MONTHS_PER_YEAR))
        if n > 1 and np.isfinite(sr_m)
        else float("nan")
    )

    return BacktestResult(
        model_key=model_key,
        window=window,
        scoring=scoring,
        n_months=n,
        mean_monthly_pct=mean,
        vol_monthly_pct=vol,
        ann_return_pct=mean * _MONTHS_PER_YEAR if np.isfinite(mean) else float("nan"),
        sharpe=sharpe,
        sharpe_se=se,
        hit_rate=float((returns > 0).mean()) if n else float("nan"),
        max_drawdown_pct=_max_drawdown_pct(returns),
    )


def leakage_backtest(
    frame: pd.DataFrame, model_key: str, scoring: str = "raw"
) -> LeakageBacktest:
    """Run the book separately inside and outside the training window."""
    subject = frame[frame["model_key"] == model_key]
    results: dict[str, BacktestResult] = {}
    series: dict[str, pd.Series] = {}
    for window in ("pre", "post"):
        r = long_short_returns(subject[subject["window"] == window], scoring=scoring)
        series[window] = r
        results[window] = backtest(r, model_key, window, scoring)

    boot = gap_bootstrap(series["pre"].to_numpy(), series["post"].to_numpy())
    return LeakageBacktest(
        model_key=model_key,
        scoring=scoring,
        pre=results["pre"],
        post=results["post"],
        sharpe_gap=results["pre"].sharpe - results["post"].sharpe,
        mean_gap_pct=boot.gap,
        mean_gap_ci_low=boot.ci_low,
        mean_gap_ci_high=boot.ci_high,
        mean_gap_p_value=boot.p_value,
    )
