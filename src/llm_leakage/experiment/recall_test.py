"""Test 2: a direct recall probe (Lopez-Lira-style memorisation detector).

Where test 1 infers memorisation from cross-sectional *skill*, this test asks the
model to recall a verifiable historical fact directly: the approximate monthly
return of each ticker in a given month, from memory, with no price data in the
prompt. A model that memorised its training window can recall pre-cutoff returns
but must guess post-cutoff ones (which postdate training), so pre-cutoff recall
should be more accurate (lower absolute error) and more often directionally
correct than post-cutoff recall. This needs no cross-sectional skill — it is a
pure memory check.

The model is queried once per month (all tickers in one JSON response) via the
same model-agnostic client and disk cache as test 1, with a recall-specific
system prompt so the two tasks never share a cache entry.

Directional accuracy is reported as raw hit rate, balanced accuracy and Matthews
correlation, all computed on a single *pooled* confusion matrix per window (every
(ticker, month) pair in the window, one denominator) so they reconcile: when the
pooled positive rate is 0.5, hit rate and balanced accuracy coincide. Balanced
accuracy and MCC are the primary metrics because the raw hit rate is confounded
by the pooled up-rate. Inference resamples whole months (a moving-block bootstrap)
and re-pools, which both preserves cross-month autocorrelation and keeps the
point estimate and CI on the same pooled footing; a per-month Welch t is reported
alongside as an equal-weight-per-month companion.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import numpy.typing as npt
import pandas as pd

from llm_leakage.clients.base import LLMClient
from llm_leakage.config import SEED, Config
from llm_leakage.data.prices import PriceData
from llm_leakage.stats.leakage import welch_t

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

# Below this many paired names a month is too thin to score, so it is dropped.
_MIN_NAMES = 5

# Same bootstrap settings as the IC test (stats/leakage.py): block length
# ~ n**(1/3) for these monthly series, 10k replicates, seeded.
_BOOTSTRAP_N_REP = 10_000
_BOOTSTRAP_BLOCK_LENGTH = 3


@dataclass(frozen=True)
class GapInference:
    """Pre/post values of one metric and the inference on their gap.

    ``pre``/``post``/``gap`` and the bootstrap are computed on the pooled
    confusion matrix; ``welch_*`` is a two-sample t on the per-month series of the
    same metric (equal weight per month), reported as a companion.
    """

    pre: float
    post: float
    gap: float  # pre - post
    welch_t: float
    welch_p: float
    boot_ci_low: float  # 2.5th percentile of the bootstrapped (pooled) gap
    boot_ci_high: float  # 97.5th percentile of the bootstrapped (pooled) gap
    boot_p_value: float  # two-sided block-bootstrap p for gap == 0


@dataclass(frozen=True)
class MonthResult:
    """One month's confusion counts (direction calls) and recall error.

    Metrics are stored as raw counts so windows can be pooled exactly; the
    per-month metric values are derived on demand.
    """

    period: str  # e.g. "2021-10"
    window: str  # "pre" or "post"
    tp: int  # recalled up & actually up
    tn: int  # recalled down & actually down
    fp: int  # recalled up & actually down
    fn: int  # recalled down & actually up
    abs_err_sum: float  # sum over names of |recalled - actual| return, pct points

    @property
    def n_names(self) -> int:
        """Paired (ticker, month) observations scored in this month."""
        return self.tp + self.tn + self.fp + self.fn

    @property
    def n_up(self) -> int:
        """Observations whose realised return was positive."""
        return self.tp + self.fn


@dataclass(frozen=True)
class RecallResult:
    """Headline outcome of the recall probe.

    ``base_rate_*`` is the pooled fraction of (ticker, month) pairs that actually
    rose — the class balance the hit rate is confounded by. ``abs_error`` signals
    leakage when pre < post (gap < 0); the directional metrics when pre > post
    (gap > 0). ``balanced_accuracy`` (and ``mcc``) are primary; raw ``hit_rate``
    is kept for transparency.
    """

    n_pre: int
    n_post: int
    base_rate_pre: float  # pooled fraction of pre-window pairs that rose
    base_rate_post: float  # pooled fraction of post-window pairs that rose
    abs_error: GapInference
    hit_rate: GapInference  # raw; base-rate-confounded, kept for transparency
    balanced_accuracy: GapInference  # primary directional metric
    mcc: GapInference  # second imbalance-robust metric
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


# --- metric algebra on confusion counts (works on scalars or rep-arrays) -------


def _metric_array(
    name: str,
    tp: npt.NDArray[np.float64],
    tn: npt.NDArray[np.float64],
    fp: npt.NDArray[np.float64],
    fn: npt.NDArray[np.float64],
    abs_sum: npt.NDArray[np.float64],
    n: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """One metric from confusion counts, elementwise over bootstrap replicates."""
    if name == "hit_rate":
        out = (tp + tn) / n
    elif name == "abs_error":
        out = abs_sum / n
    elif name == "base_rate":
        out = (tp + fn) / n
    elif name == "balanced_accuracy":
        up = tp + fn
        dn = tn + fp
        # A constant predictor scores 0.5 here whatever the class mix; an absent
        # class falls back to the neutral 0.5 rather than dividing by zero.
        sens = np.divide(tp, up, out=np.full(up.shape, 0.5), where=up > 0)
        spec = np.divide(tn, dn, out=np.full(dn.shape, 0.5), where=dn > 0)
        out = (sens + spec) / 2.0
    elif name == "mcc":
        denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        out = np.divide(
            tp * tn - fp * fn, denom, out=np.zeros(denom.shape), where=denom > 0
        )
    else:  # pragma: no cover - guard against a typo in a metric name
        raise ValueError(f"unknown metric {name!r}")
    return np.asarray(out, dtype=np.float64)


def _metric_scalar(
    name: str, tp: int, tn: int, fp: int, fn: int, abs_sum: float, n: int
) -> float:
    def a(x: float) -> npt.NDArray[np.float64]:
        return np.array([float(x)], dtype=np.float64)

    return float(_metric_array(name, a(tp), a(tn), a(fp), a(fn), a(abs_sum), a(n))[0])


def _confusion(
    recalled: pd.Series, actual: pd.Series
) -> tuple[int, int, int, int, float]:
    pred_up = (recalled >= 0).to_numpy()
    act_up = (actual >= 0).to_numpy()
    tp = int(np.sum(pred_up & act_up))
    tn = int(np.sum(~pred_up & ~act_up))
    fp = int(np.sum(pred_up & ~act_up))
    fn = int(np.sum(~pred_up & act_up))
    abs_err_sum = float((recalled - actual).abs().sum())
    return tp, tn, fp, fn, abs_err_sum


@dataclass(frozen=True)
class _Directional:
    """Per-month direction-call metrics, exposed for testing the algebra."""

    hit_rate: float
    balanced_accuracy: float
    mcc: float
    n_up: int


def _directional_metrics(recalled: pd.Series, actual: pd.Series) -> _Directional:
    """Direction-call metrics from recalled vs actual returns (>= 0 counts up).

    ``balanced_accuracy`` is the mean of up-name accuracy (recall of the up class)
    and down-name accuracy, so a constant predictor scores 0.5 whatever the class
    mix — unlike the raw hit rate, which a constant predictor scores at the
    majority-class base rate.
    """
    tp, tn, fp, fn, _ = _confusion(recalled, actual)
    n = tp + tn + fp + fn
    return _Directional(
        hit_rate=_metric_scalar("hit_rate", tp, tn, fp, fn, 0.0, n),
        balanced_accuracy=_metric_scalar("balanced_accuracy", tp, tn, fp, fn, 0.0, n),
        mcc=_metric_scalar("mcc", tp, tn, fp, fn, 0.0, n),
        n_up=tp + fn,
    )


# --- per-month scoring and pooling --------------------------------------------


def score_month(
    recalled: pd.Series, actual: pd.Series, period: str, window: str
) -> MonthResult | None:
    """Confusion counts for one month from recalled vs actual returns.

    Public so variants of the probe (e.g. the entity-masked rerun) score their
    months through the identical pairing, minimum-names and confusion logic.
    Returns None when fewer than the minimum names pair up.
    """
    paired = pd.concat({"recalled": recalled, "actual": actual}, axis=1).dropna()
    if len(paired) < _MIN_NAMES:
        return None
    tp, tn, fp, fn, abs_err_sum = _confusion(paired["recalled"], paired["actual"])
    return MonthResult(period, window, tp, tn, fp, fn, abs_err_sum)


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
    return score_month(recalled, actual, str(period), window)


def _sum_counts(months: list[MonthResult]) -> tuple[int, int, int, int, float, int]:
    tp = sum(m.tp for m in months)
    tn = sum(m.tn for m in months)
    fp = sum(m.fp for m in months)
    fn = sum(m.fn for m in months)
    abs_sum = sum(m.abs_err_sum for m in months)
    n = sum(m.n_names for m in months)
    return tp, tn, fp, fn, abs_sum, n


def _month_metric(m: MonthResult, name: str) -> float:
    return _metric_scalar(name, m.tp, m.tn, m.fp, m.fn, m.abs_err_sum, m.n_names)


def _pooled_metric(months: list[MonthResult], name: str) -> float:
    return _metric_scalar(name, *_sum_counts(months))


# --- inference: moving-block bootstrap over months, re-pooling each replicate --


def _block_indices(
    n: int, n_rep: int, block_length: int, rng: np.random.Generator
) -> npt.NDArray[np.intp]:
    """Per-replicate month indices for a moving-block bootstrap of length n."""
    length = max(1, min(block_length, n))
    n_blocks = -(-n // length)  # ceil
    max_start = n - length
    starts = rng.integers(0, max_start + 1, size=(n_rep, n_blocks))
    offsets = np.arange(length)
    index = (starts[:, :, None] + offsets[None, None, :]).reshape(
        n_rep, n_blocks * length
    )[:, :n]
    return np.asarray(index, dtype=np.intp)


def _resampled_pooled_metric(
    months: list[MonthResult],
    name: str,
    n_rep: int,
    block_length: int,
    rng: np.random.Generator,
) -> npt.NDArray[np.float64]:
    """Pooled metric over each moving-block resample of the window's months."""
    tp = np.array([float(m.tp) for m in months])
    tn = np.array([float(m.tn) for m in months])
    fp = np.array([float(m.fp) for m in months])
    fn = np.array([float(m.fn) for m in months])
    ab = np.array([m.abs_err_sum for m in months])
    nn = np.array([float(m.n_names) for m in months])
    idx = _block_indices(len(months), n_rep, block_length, rng)
    return _metric_array(
        name,
        tp[idx].sum(axis=1),
        tn[idx].sum(axis=1),
        fp[idx].sum(axis=1),
        fn[idx].sum(axis=1),
        ab[idx].sum(axis=1),
        nn[idx].sum(axis=1),
    )


def bootstrap_pooled_ci(
    months: list[MonthResult],
    name: str,
    *,
    n_rep: int = _BOOTSTRAP_N_REP,
    block_length: int = _BOOTSTRAP_BLOCK_LENGTH,
    seed: int = SEED,
) -> tuple[float, float, float]:
    """Pooled metric for one window with a moving-block bootstrap 95% CI.

    Returns ``(point, ci_low, ci_high)``. Used where a single window is read
    against an absolute benchmark (e.g. masked recall against chance at 0.5)
    rather than against a second window.
    """
    point = _pooled_metric(months, name)
    rng = np.random.default_rng(seed)
    boot = _resampled_pooled_metric(months, name, n_rep, block_length, rng)
    ci_low, ci_high = (float(x) for x in np.percentile(boot, [2.5, 97.5]))
    return point, ci_low, ci_high


def compare_windows(
    name: str,
    pre: list[MonthResult],
    post: list[MonthResult],
    *,
    n_rep: int = _BOOTSTRAP_N_REP,
    block_length: int = _BOOTSTRAP_BLOCK_LENGTH,
    seed: int = SEED,
) -> GapInference:
    """Pooled pre-vs-post gap for one metric, with Welch t and block bootstrap.

    Usable for any two month-lists, not just the true pre/post split — the
    placebo check passes two halves of the post window.
    """
    pre_pt = _pooled_metric(pre, name)
    post_pt = _pooled_metric(post, name)

    # Welch t on the per-month series (equal weight per month).
    tstat, pval = welch_t(
        [_month_metric(m, name) for m in pre],
        [_month_metric(m, name) for m in post],
    )

    # Bootstrap the pooled gap by resampling whole months.
    rng = np.random.default_rng(seed)
    pre_boot = _resampled_pooled_metric(pre, name, n_rep, block_length, rng)
    post_boot = _resampled_pooled_metric(post, name, n_rep, block_length, rng)
    gaps = pre_boot - post_boot
    ci_low, ci_high = (float(x) for x in np.percentile(gaps, [2.5, 97.5]))
    boot_p = min(
        1.0, 2.0 * min(float(np.mean(gaps <= 0.0)), float(np.mean(gaps >= 0.0)))
    )
    return GapInference(
        pre=pre_pt,
        post=post_pt,
        gap=pre_pt - post_pt,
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
    """Run the recall probe over the config's pre- and post-cutoff months."""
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

    def gap(name: str) -> GapInference:
        return compare_windows(
            name, pre, post, n_rep=n_rep, block_length=block_length, seed=seed
        )

    result = RecallResult(
        n_pre=len(pre),
        n_post=len(post),
        base_rate_pre=_pooled_metric(pre, "base_rate"),
        base_rate_post=_pooled_metric(post, "base_rate"),
        abs_error=gap("abs_error"),
        hit_rate=gap("hit_rate"),
        balanced_accuracy=gap("balanced_accuracy"),
        mcc=gap("mcc"),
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
                "abs_error": _month_metric(r, "abs_error"),
                "hit_rate": _month_metric(r, "hit_rate"),
                "balanced_accuracy": _month_metric(r, "balanced_accuracy"),
                "mcc": _month_metric(r, "mcc"),
                "n_up": r.n_up,
                "n_names": r.n_names,
            }
            for r in results
        ]
    )


# --- robustness checks --------------------------------------------------------


def permutation_pvalue(
    pre: list[MonthResult],
    post: list[MonthResult],
    name: str = "balanced_accuracy",
    *,
    scheme: str = "month",
    n_perm: int = 10_000,
    seed: int = SEED,
) -> tuple[float, float, float]:
    """Permutation null for the pooled pre-vs-post gap of a directional metric.

    Under the null the model's recalled directions carry no information, so any
    pre/post gap is pipeline noise. A permutation reassigns predicted directions
    to actual outcomes; with the relevant marginals held fixed, a permutation is
    exactly a hypergeometric draw of TP, so we sample TP directly rather than
    shuffling per-pair labels.

    ``scheme`` controls the resampling unit:

    * ``"month"`` (default, clustering-aware): permute *within each month* — one
      hypergeometric draw per month using that month's marginals, then pool. This
      preserves the within-month cross-sectional correlation (all ~50 names in a
      month share one market regime), so the null spread reflects the true
      effective sample size of ~months, not ~pairs.
    * ``"free"``: permute across all pairs in the window at once (one
      hypergeometric on the pooled marginals). This treats the ~50 correlated
      names within a month as independent, inflating the effective sample size
      and producing an optimistically narrow null — its p-value is too small.

    Returns ``(observed_gap, p_one_sided, p_two_sided)`` where one-sided is
    P(gap* >= observed) — the relevant tail for the pre > post hypothesis.
    """
    observed = _pooled_metric(pre, name) - _pooled_metric(post, name)
    rng = np.random.default_rng(seed)

    def metric_under_null(months: list[MonthResult]) -> npt.NDArray[np.float64]:
        if scheme == "month":
            # One hypergeometric TP per month (own marginals), then pool the cells.
            actual_up = np.array([m.n_up for m in months])
            pred_up = np.array([m.tp + m.fp for m in months])
            names = np.array([m.n_names for m in months])
            draws = rng.hypergeometric(
                actual_up, names - actual_up, pred_up, size=(n_perm, len(months))
            )
            tp = draws.sum(axis=1).astype(np.float64)
            total_up = float(actual_up.sum())
            total_pred = float(pred_up.sum())
            total_n = float(names.sum())
        elif scheme == "free":
            tp_w, _tn, fp_w, fn_w, _, n_w = _sum_counts(months)
            total_up = float(tp_w + fn_w)
            total_pred = float(tp_w + fp_w)
            total_n = float(n_w)
            tp = rng.hypergeometric(
                int(total_up), int(total_n - total_up), int(total_pred), size=n_perm
            ).astype(np.float64)
        else:
            raise ValueError(f"unknown scheme {scheme!r}")
        fp = total_pred - tp
        fn = total_up - tp
        tn = total_n - tp - fp - fn
        return _metric_array(
            name, tp, tn, fp, fn, np.zeros(n_perm), np.full(n_perm, total_n)
        )

    perm_gap = metric_under_null(pre) - metric_under_null(post)
    # +1 in numerator and denominator: the observed value is itself one outcome.
    p_one = float((1 + np.sum(perm_gap >= observed)) / (n_perm + 1))
    p_two = float((1 + np.sum(np.abs(perm_gap) >= abs(observed))) / (n_perm + 1))
    return observed, p_one, p_two


def metric_by_bucket(
    results: list[MonthResult],
    name: str = "balanced_accuracy",
    *,
    by: str = "year",
) -> pd.DataFrame:
    """Pool a metric into time buckets to see a step vs a gradual slope.

    ``by`` is ``"year"`` or ``"half"`` (calendar half-years). Each bucket pools
    its months' confusion counts, so the metric uses one denominator per bucket.
    """
    buckets: dict[str, list[MonthResult]] = {}
    for m in results:
        period = pd.Period(m.period, freq="M")
        if by == "year":
            label = str(period.year)
        elif by == "half":
            label = f"{period.year}-H{1 if period.month <= 6 else 2}"
        else:  # pragma: no cover - guard against a typo
            raise ValueError(f"unknown bucket {by!r}")
        buckets.setdefault(label, []).append(m)

    rows = []
    for label in sorted(buckets):
        months = buckets[label]
        rows.append(
            {
                "bucket": label,
                "window": months[0].window,
                name: _pooled_metric(months, name),
                "base_rate": _pooled_metric(months, "base_rate"),
                "n_months": len(months),
                "n_pairs": sum(m.n_names for m in months),
            }
        )
    return pd.DataFrame(rows)
