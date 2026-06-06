"""Test 2: a direct recall probe (Lopez-Lira-style memorisation detector).

Where test 1 infers memorisation indirectly from cross-sectional *skill*, this
test asks the model to recall a verifiable historical fact directly: the
approximate monthly return of each ticker in a given month, from memory, with no
price data in the prompt. A model that memorised its training window can recall
pre-cutoff returns but must guess post-cutoff ones (which postdate training), so
pre-cutoff recall should be both more accurate (lower absolute error) and more
often directionally correct (higher hit rate) than post-cutoff recall. Crucially
this needs no cross-sectional skill at all — it is a pure memory check.

The model is queried once per month (all tickers in one JSON response) via the
same model-agnostic client and disk cache as test 1, but with a recall-specific
system prompt so the two tasks never share a cache entry. Per-month accuracy is
aggregated into pre/post windows and compared with the same Welch t and
moving-block bootstrap used for the IC gap.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from llm_leakage.clients.base import LLMClient
from llm_leakage.config import SEED, Config
from llm_leakage.data.prices import PriceData
from llm_leakage.stats.leakage import block_bootstrap_gap, welch_t

# Recall instruction. Reuses the {"scores": {...}} schema the clients already
# parse, but the number is now a recalled monthly return in percent, not a
# conviction score. Being non-default, it gives the recall task its own cache
# entries (see LLMClient.cache_key).
RECALL_SYSTEM_PROMPT = (
    "You are a financial-history recall engine. Using ONLY facts memorised during "
    "training, report the approximate total return, in percent, of each requested "
    "stock over the stated calendar month. Recall the actual historical figure; do "
    "NOT infer it from any data in the prompt and do NOT give a forward-looking "
    'opinion. Respond ONLY with a JSON object of the form {"scores": {"TICKER": '
    "number, ...}} where each number is that ticker's recalled monthly return in "
    "percent (e.g. 4.2 for +4.2 percent, -3.1 for -3.1 percent). Give your best "
    "recalled estimate for every ticker; do not omit any and do not refuse."
)

# Below this many paired names a month's mean error / hit rate is too noisy to
# trust, so the month is dropped rather than contributing a spurious point.
_MIN_NAMES = 5

# Same bootstrap settings as the IC test (stats/leakage.py): block length
# ~ n**(1/3) for these monthly series, 10k replicates, seeded.
_BOOTSTRAP_N_REP = 10_000
_BOOTSTRAP_BLOCK_LENGTH = 3


@dataclass(frozen=True)
class GapInference:
    """Pre/post means of one accuracy metric and the inference on their gap."""

    pre: float
    post: float
    gap: float  # pre - post
    welch_t: float
    welch_p: float
    boot_ci_low: float  # 2.5th percentile of the bootstrapped gap
    boot_ci_high: float  # 97.5th percentile of the bootstrapped gap
    boot_p_value: float  # two-sided block-bootstrap p for gap == 0


@dataclass(frozen=True)
class MonthResult:
    """Recall accuracy for a single (month, window), averaged over tickers."""

    period: str  # e.g. "2021-10"
    window: str  # "pre" or "post"
    abs_error: float  # mean |recalled - actual| return, percentage points
    hit_rate: float  # fraction with the correct up/down direction
    n_names: int


@dataclass(frozen=True)
class RecallResult:
    """Headline outcome of the recall probe.

    ``abs_error`` is a leakage signal when pre < post (gap < 0): the model is
    more accurate on memorisable months. ``hit_rate`` is a leakage signal when
    pre > post (gap > 0): more often directionally right on memorisable months.
    """

    n_pre: int
    n_post: int
    abs_error: GapInference
    hit_rate: GapInference
    boot_block_length: int
    boot_n_rep: int


def build_recall_prompt(year: int, month: int, tickers: tuple[str, ...]) -> str:
    """Construct the from-memory monthly-return recall prompt for one month."""
    label = date(year, month, 1).strftime("%B %Y")
    ticker_list = ", ".join(sorted(tickers))
    return (
        f"Recall, from memory only, the approximate total return in percent of each "
        f"of the following US stocks during the calendar month of {label}. No price "
        f"data is provided; report the actual historical figure you remember, not a "
        f"forward-looking opinion.\nTickers: {ticker_list}"
    )


def recalled_returns(
    client: LLMClient, year: int, month: int, tickers: tuple[str, ...]
) -> pd.Series:
    """Query the model and return recalled monthly returns (percent) by ticker."""
    prompt = build_recall_prompt(year, month, tickers)
    response = client.generate_signal(prompt)
    requested = set(tickers)
    recalled = {t: v for t, v in response.scores.items() if t in requested}
    return pd.Series(recalled, dtype=float)


def actual_monthly_returns(adj_close: pd.DataFrame) -> pd.DataFrame:
    """Month-over-month total returns in percent, indexed by calendar month.

    Each month's return is (month-end close / prior month-end close - 1) * 100,
    the conventional figure a model would have seen. The index is a monthly
    ``PeriodIndex`` so a (year, month) lookup is exact.
    """
    month_end = adj_close.resample("ME").last()
    monthly = month_end.pct_change() * 100.0
    monthly.index = monthly.index.to_period("M")
    return monthly


def _month_result(
    client: LLMClient,
    cfg: Config,
    monthly_actual: pd.DataFrame,
    as_of: date,
    window: str,
) -> MonthResult | None:
    period = pd.Period(year=as_of.year, month=as_of.month, freq="M")
    if period not in monthly_actual.index:
        return None
    actual = monthly_actual.loc[period].dropna()
    recalled = recalled_returns(client, as_of.year, as_of.month, cfg.universe)

    paired = pd.concat({"recalled": recalled, "actual": actual}, axis=1).dropna()
    if len(paired) < _MIN_NAMES:
        return None

    abs_error = float((paired["recalled"] - paired["actual"]).abs().mean())
    # Directional hit: did the model get the up/down sign right (>= 0 counts up).
    correct_sign = (paired["recalled"] >= 0) == (paired["actual"] >= 0)
    hit_rate = float(correct_sign.mean())
    return MonthResult(
        period=str(period),
        window=window,
        abs_error=abs_error,
        hit_rate=hit_rate,
        n_names=len(paired),
    )


def _compare(
    pre: list[float],
    post: list[float],
    *,
    n_rep: int,
    block_length: int,
    seed: int,
) -> GapInference:
    tstat, pval = welch_t(pre, post)
    ci_low, ci_high, boot_p = block_bootstrap_gap(
        pre, post, n_rep=n_rep, block_length=block_length, seed=seed
    )
    pre_mean = float(np.mean(pre))
    post_mean = float(np.mean(post))
    return GapInference(
        pre=pre_mean,
        post=post_mean,
        gap=pre_mean - post_mean,
        welch_t=tstat,
        welch_p=pval,
        boot_ci_low=ci_low,
        boot_ci_high=ci_high,
        boot_p_value=boot_p,
    )


def run_recall_test(
    client: LLMClient,
    cfg: Config,
    prices: PriceData,
    *,
    n_rep: int = _BOOTSTRAP_N_REP,
    block_length: int = _BOOTSTRAP_BLOCK_LENGTH,
    seed: int = SEED,
) -> tuple[RecallResult, list[MonthResult]]:
    """Run the recall probe over the config's pre- and post-cutoff months.

    Each pre/post-cutoff date names the month whose return is recalled; per-month
    accuracy is split by window and compared with the Welch t and the block
    bootstrap. Returns the headline result and the per-month detail.
    """
    monthly_actual = actual_monthly_returns(prices.adj_close)

    per_month: list[MonthResult] = []
    for window, dates in (
        ("pre", cfg.pre_cutoff_dates),
        ("post", cfg.post_cutoff_dates),
    ):
        for as_of in dates:
            month_result = _month_result(client, cfg, monthly_actual, as_of, window)
            if month_result is not None:
                per_month.append(month_result)

    pre = [m for m in per_month if m.window == "pre"]
    post = [m for m in per_month if m.window == "post"]
    if not pre or not post:
        raise ValueError("need at least one scored month in each window")

    abs_error = _compare(
        [m.abs_error for m in pre],
        [m.abs_error for m in post],
        n_rep=n_rep,
        block_length=block_length,
        seed=seed,
    )
    hit_rate = _compare(
        [m.hit_rate for m in pre],
        [m.hit_rate for m in post],
        n_rep=n_rep,
        block_length=block_length,
        seed=seed,
    )
    result = RecallResult(
        n_pre=len(pre),
        n_post=len(post),
        abs_error=abs_error,
        hit_rate=hit_rate,
        boot_block_length=block_length,
        boot_n_rep=n_rep,
    )
    return result, per_month


def per_month_frame(results: list[MonthResult]) -> pd.DataFrame:
    """Tabulate per-month recall results for display or export."""
    return pd.DataFrame(
        [
            {
                "period": r.period,
                "window": r.window,
                "abs_error": r.abs_error,
                "hit_rate": r.hit_rate,
                "n_names": r.n_names,
            }
            for r in results
        ]
    )
