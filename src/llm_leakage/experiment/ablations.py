"""Ablations that say *what* is being remembered, not only that something is.

A pre/post IC gap establishes that the model does better inside its training
window. It does not establish what the model is doing. Two ablations narrow it
down, and they differ in what they break.

``counterfactual_date``
    Keep the response exactly as given, but score month M's answer against a
    *different* month's realised returns. Entity knowledge is untouched; only the
    binding between the entity and the date is broken. If the in-window IC is
    month-specific recall it must collapse, because the model's answer for March
    2022 should say nothing about September 2022. If it survives against
    arbitrary months, the model is not recalling months at all: it is applying a
    standing tilt that happens to pay over that period. This runs on cached
    responses and costs nothing.

``counterfactual_sharpe``
    The same re-pairing, carried through to the portfolio. With 24 monthly
    observations a dollar-neutral book built on a random signal has a null Sharpe
    standard deviation near 0.75, so an unqualified 2.1 invites the objection
    that it is small-sample luck. Re-pairing supplies the null non-parametrically
    and, unlike a synthetic noise signal, preserves both the real return
    distribution and the real structure of the model's answers.

Both permute the *pairing* between answers and outcomes while holding both
marginals fixed, which is what isolates date binding from everything else.

Implementation note. Each test evaluates its statistic under 10,000 pairings. Done
naively that is 10,000 recomputations of every cross-sectional correlation, which
is slow enough to discourage running it. Because a pairing only ever selects one
cell per row from the matrix of all (answer month, outcome month) combinations,
that matrix is computed once and each replicate becomes a gather and a mean. The
statistic is unchanged; only the arithmetic is reorganised, and
``tests/unit/test_ablations.py`` pins the refactor against a direct evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

from llm_leakage.config import SEED
from llm_leakage.stats.crosssec import SCORINGS
from llm_leakage.stats.permutation import N_PERMUTATIONS, permutation_p_value

_MONTHS_PER_YEAR = 12

# Below this many paired names a monthly cross-section is too thin to score, so
# the (answer month, outcome month) cell contributes nothing rather than a
# spurious value.
_MIN_CROSS_SECTION = 5


@dataclass(frozen=True)
class CounterfactualResult:
    """True-pairing IC against the distribution of mismatched-pairing ICs."""

    model_key: str
    window: str
    scoring: str
    ic_true: float  # IC when each month's answer is scored on its own returns
    ic_shuffled_mean: float  # mean IC across mismatched pairings
    ic_shuffled_sd: float
    p_value: float  # add-one permutation p (Phipson and Smyth, 2010)
    n_permutations: int
    n_months: int


@dataclass(frozen=True)
class CounterfactualSharpe:
    """Backtest Sharpe against the distribution of mismatched-pairing Sharpes."""

    model_key: str
    window: str
    sharpe_true: float
    sharpe_shuffled_mean: float
    sharpe_shuffled_sd: float
    p_value: float
    n_permutations: int
    n_months: int


def _by_month(
    frame: pd.DataFrame, model_key: str, window: str, column: str
) -> dict[pd.Period, pd.Series]:
    subject = frame[(frame["model_key"] == model_key) & (frame["window"] == window)]
    return {
        period: group.set_index("ticker")[column]
        for period, group in subject.groupby("period", observed=True)
    }


def _derangements(
    n: int, n_permutations: int, seed: int
) -> npt.NDArray[np.int64]:
    """``n_permutations`` permutations of ``0..n-1`` with no fixed point.

    Rejection sampling rather than a shuffle: a permutation that leaves a month
    paired with its own returns would put true pairings inside the "shuffled"
    set, biasing the null toward the observed statistic.
    """
    rng = np.random.default_rng(seed)
    identity = np.arange(n)
    out = np.empty((n_permutations, n), dtype=np.int64)
    for b in range(n_permutations):
        while True:
            perm = rng.permutation(n)
            if not np.any(perm == identity):
                break
        out[b] = perm
    return out


def _pairwise_ic(
    preds: dict[pd.Period, pd.Series], actuals: dict[pd.Period, pd.Series]
) -> npt.NDArray[np.float64]:
    """Matrix of Spearman ICs for every (answer month, outcome month) pair."""
    months = sorted(preds)
    grid = np.full((len(months), len(months)), np.nan)
    for i, answer_month in enumerate(months):
        for j, outcome_month in enumerate(months):
            paired = pd.concat(
                {"p": preds[answer_month], "a": actuals[outcome_month]}, axis=1
            ).dropna()
            if len(paired) >= _MIN_CROSS_SECTION:
                grid[i, j] = paired["p"].corr(paired["a"], method="spearman")
    return grid


def _gather_mean(
    grid: npt.NDArray[np.float64], pairings: npt.NDArray[np.int64]
) -> npt.NDArray[np.float64]:
    """Mean of the selected cell per row, for each pairing. NaN cells ignored."""
    rows = np.arange(grid.shape[0])
    selected = grid[rows[None, :], pairings]
    with np.errstate(invalid="ignore"):
        return np.asarray(np.nanmean(selected, axis=1), dtype=np.float64)


def counterfactual_date(
    panel: pd.DataFrame,
    model_key: str,
    window: str = "pre",
    scoring: str = "xs",
    n_permutations: int = N_PERMUTATIONS,
    seed: int = SEED,
) -> CounterfactualResult:
    """Score each month's answer against other months' returns."""
    pred_col, actual_col = SCORINGS[scoring]
    preds = _by_month(panel, model_key, window, pred_col)
    actuals = _by_month(panel, model_key, window, actual_col)
    months = sorted(preds)
    if len(months) < 3:
        raise ValueError(f"{model_key}/{window}: need >=3 months, have {len(months)}")

    grid = _pairwise_ic(preds, actuals)
    ic_true = float(np.nanmean(np.diag(grid)))
    draws = _gather_mean(grid, _derangements(len(months), n_permutations, seed))

    return CounterfactualResult(
        model_key=model_key,
        window=window,
        scoring=scoring,
        ic_true=ic_true,
        ic_shuffled_mean=float(np.nanmean(draws)),
        ic_shuffled_sd=float(np.nanstd(draws, ddof=1)),
        p_value=permutation_p_value(ic_true, draws),
        n_permutations=n_permutations,
        n_months=len(months),
    )


def counterfactual_sharpe(
    panel: pd.DataFrame,
    model_key: str,
    window: str = "pre",
    scoring: str = "raw",
    n_permutations: int = N_PERMUTATIONS,
    seed: int = SEED,
) -> CounterfactualSharpe:
    """Null distribution of the long-short Sharpe under mismatched month pairing."""
    from llm_leakage.stats.portfolio import rank_weights

    pred_col, actual_col = SCORINGS[scoring]
    preds = _by_month(panel, model_key, window, pred_col)
    actuals = _by_month(panel, model_key, window, actual_col)
    months = sorted(preds)
    if len(months) < 3:
        raise ValueError(f"{model_key}/{window}: need >=3 months, have {len(months)}")

    weights = {period: rank_weights(series) for period, series in preds.items()}
    grid = np.full((len(months), len(months)), np.nan)
    for i, answer_month in enumerate(months):
        for j, outcome_month in enumerate(months):
            paired = pd.concat(
                {"w": weights[answer_month], "a": actuals[outcome_month]}, axis=1
            ).dropna()
            if len(paired) >= _MIN_CROSS_SECTION:
                grid[i, j] = float((paired["w"] * paired["a"]).sum())

    def _sharpe(returns: npt.NDArray[np.float64]) -> float:
        finite = returns[np.isfinite(returns)]
        if len(finite) < 2:
            return float("nan")
        sd = float(finite.std(ddof=1))
        if sd <= 0:
            return float("nan")
        return float(finite.mean() / sd * np.sqrt(_MONTHS_PER_YEAR))

    true = _sharpe(np.diag(grid))
    pairings = _derangements(len(months), n_permutations, seed)
    rows = np.arange(len(months))
    draws = np.array([_sharpe(grid[rows, perm]) for perm in pairings])

    return CounterfactualSharpe(
        model_key=model_key,
        window=window,
        sharpe_true=true,
        sharpe_shuffled_mean=float(np.nanmean(draws)),
        sharpe_shuffled_sd=float(np.nanstd(draws, ddof=1)),
        p_value=permutation_p_value(true, draws),
        n_permutations=n_permutations,
        n_months=len(months),
    )
