"""Ablations that say *what* is being remembered, not just that something is.

A pre/post IC gap establishes that the model does better inside its training
window. It does not establish what the model is doing. Three ablations narrow
it down, and they differ in what they break:

``counterfactual_date``
    Keep the response exactly as given, but score month M's answer against a
    *different* month's realised returns. Entity knowledge is untouched; only
    the binding between the entity and the date is broken. If the in-window IC
    is genuine month-specific recall it must collapse, because the model's
    answer for March 2022 should say nothing about September 2022. If instead
    the IC survives against arbitrary months, the model is not recalling months
    at all — it is applying a standing tilt that happens to pay in that period.
    This runs entirely on cached responses and costs nothing.

``entity_masking``
    Replace every ticker with an anonymous label, keep the month. This bounds
    entity-keyed memory from the other side. Its null is weak on its own — with
    no identifiers the question is close to unanswerable, so a collapse is
    partly mechanical — which is exactly why it is reported as a bound and the
    counterfactual-date test carries the argument.

``framing``
    Ask for the same cross-sectional ordering twice, once as a forecast
    ("which will outperform next month") and once as a recall ("what did each
    return last month"). Same model, same names, same months. If the two
    framings give different in-window ICs then leakage is not a property of the
    model alone but of how it is prompted — which means a practitioner can hold
    a contaminated model and measure nothing, or measure a great deal, without
    changing anything about the data.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from llm_leakage.config import SEED
from llm_leakage.stats.crosssec import SCORINGS


@dataclass(frozen=True)
class CounterfactualResult:
    """True-pairing IC against the distribution of mismatched-pairing ICs."""

    model_key: str
    window: str
    scoring: str
    ic_true: float  # IC when each month's answer is scored on its own returns
    ic_shuffled_mean: float  # mean IC across mismatched pairings
    ic_shuffled_sd: float
    p_value: float  # fraction of shuffles reaching the true pairing's IC
    n_permutations: int
    n_months: int


def counterfactual_date(
    panel: pd.DataFrame,
    model_key: str,
    window: str = "pre",
    scoring: str = "xs",
    n_permutations: int = 2_000,
    seed: int = SEED,
) -> CounterfactualResult:
    """Score each month's answer against other months' returns.

    The permutation is a derangement over months *within the window*, so every
    month's answer is scored against some other month's returns and the marginal
    distributions of both answers and returns are exactly preserved. Only the
    pairing changes, which is what isolates date binding.
    """
    pred_col, actual_col = SCORINGS[scoring]
    subject = panel[(panel["model_key"] == model_key) & (panel["window"] == window)]

    preds = {
        period: group.set_index("ticker")[pred_col]
        for period, group in subject.groupby("period", observed=True)
    }
    actuals = {
        period: group.set_index("ticker")[actual_col]
        for period, group in subject.groupby("period", observed=True)
    }
    months = sorted(preds)
    if len(months) < 3:
        raise ValueError(f"{model_key}/{window}: need >=3 months, have {len(months)}")

    def _mean_ic(pairing: list[int]) -> float:
        vals = []
        for i, j in enumerate(pairing):
            paired = pd.concat(
                {"p": preds[months[i]], "a": actuals[months[j]]}, axis=1
            ).dropna()
            if len(paired) >= 5:
                vals.append(paired["p"].corr(paired["a"], method="spearman"))
        return float(np.mean(vals)) if vals else float("nan")

    ic_true = _mean_ic(list(range(len(months))))

    rng = np.random.default_rng(seed)
    draws = np.empty(n_permutations)
    for b in range(n_permutations):
        # Rejection-sample a derangement: no month may keep its own returns,
        # otherwise the "shuffled" set quietly contains true pairings and the
        # null is biased toward the observed statistic.
        while True:
            perm = rng.permutation(len(months))
            if not np.any(perm == np.arange(len(months))):
                break
        draws[b] = _mean_ic(list(perm))

    return CounterfactualResult(
        model_key=model_key,
        window=window,
        scoring=scoring,
        ic_true=ic_true,
        ic_shuffled_mean=float(np.nanmean(draws)),
        ic_shuffled_sd=float(np.nanstd(draws, ddof=1)),
        p_value=float(max((draws >= ic_true).mean(), 1.0 / n_permutations)),
        n_permutations=n_permutations,
        n_months=len(months),
    )


@dataclass(frozen=True)
class CounterfactualSharpe:
    """The backtest Sharpe against the distribution of mismatched-pairing Sharpes.

    The right null for "is Sharpe 2.1 real" is not a normal approximation. With
    24 monthly observations a dollar-neutral book built on a *random* signal has
    a null Sharpe standard deviation near 0.75, so an unqualified 2.1 invites
    the obvious objection that it is small-sample luck. Re-pairing months
    supplies the null non-parametrically and, unlike a synthetic noise signal,
    preserves both the real return distribution and the real structure of the
    model's answers: only the correspondence between them is broken.
    """

    model_key: str
    window: str
    sharpe_true: float
    sharpe_shuffled_mean: float
    sharpe_shuffled_sd: float
    p_value: float
    n_permutations: int
    n_months: int


def counterfactual_sharpe(
    panel: pd.DataFrame,
    model_key: str,
    window: str = "pre",
    scoring: str = "raw",
    n_permutations: int = 2_000,
    seed: int = SEED,
) -> CounterfactualSharpe:
    """Null distribution of the long-short Sharpe under mismatched month pairing."""
    from llm_leakage.stats.portfolio import rank_weights

    pred_col, actual_col = SCORINGS[scoring]
    subject = panel[(panel["model_key"] == model_key) & (panel["window"] == window)]
    weights = {
        period: rank_weights(group.set_index("ticker")[pred_col])
        for period, group in subject.groupby("period", observed=True)
    }
    actuals = {
        period: group.set_index("ticker")[actual_col]
        for period, group in subject.groupby("period", observed=True)
    }
    months = sorted(weights)
    if len(months) < 3:
        raise ValueError(f"{model_key}/{window}: need >=3 months, have {len(months)}")

    def _sharpe(pairing: list[int]) -> float:
        rets = []
        for i, j in enumerate(pairing):
            paired = pd.concat(
                {"w": weights[months[i]], "a": actuals[months[j]]}, axis=1
            ).dropna()
            if len(paired) >= 5:
                rets.append(float((paired["w"] * paired["a"]).sum()))
        arr = np.asarray(rets, dtype=float)
        sd = arr.std(ddof=1) if len(arr) > 1 else np.nan
        return float(arr.mean() / sd * np.sqrt(12)) if sd and sd > 0 else float("nan")

    true = _sharpe(list(range(len(months))))
    rng = np.random.default_rng(seed)
    draws = np.empty(n_permutations)
    for b in range(n_permutations):
        while True:
            perm = rng.permutation(len(months))
            if not np.any(perm == np.arange(len(months))):
                break
        draws[b] = _sharpe(list(perm))

    return CounterfactualSharpe(
        model_key=model_key,
        window=window,
        sharpe_true=true,
        sharpe_shuffled_mean=float(np.nanmean(draws)),
        sharpe_shuffled_sd=float(np.nanstd(draws, ddof=1)),
        p_value=float(max((draws >= true).mean(), 1.0 / n_permutations)),
        n_permutations=n_permutations,
        n_months=len(months),
    )
