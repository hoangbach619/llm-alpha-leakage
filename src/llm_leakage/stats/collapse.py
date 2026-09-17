"""A contamination detector that never looks at the answers.

Every leakage test so far — v1's and v2's alike — needs ground truth: you score
the model against realised returns and compare windows. That limits the test to
periods where you have data, and it cannot be run on a period whose outcomes you
are not allowed to see.

This module detects contamination from the *shape of the model's responses
alone*. The mechanism is simple. Asked to recall a month it has training data
for, the model retrieves month-specific content, so its cross-sectional ordering
of the names changes from month to month. Asked about a month it has no data
for, it cannot retrieve anything, so it falls back on a standing template — a
generic ordering of large caps that is nearly identical every month.

So the diagnostic is **how much a month's answer looks like the model's other
answers**. For each month, take the rank correlation of its cross-sectional
ordering against every *other* month's ordering and average:

    low  template similarity -> answers are month-specific -> data was seen
    high template similarity -> answers are a repeated template -> no data

Leave-one-out against all other months, rather than against the previous month
alone, is deliberate. Adjacent months are genuinely correlated in the market, so
a model that recalls two consecutive months *correctly* will show high lag-1
autocorrelation for an entirely legitimate reason. Averaging over all other
months — most of them far away and uncorrelated — removes that confound and
isolates the part that is repetition rather than recall. Lag-1 is still reported
as a companion, since it is the more familiar quantity.

No prices, no returns, no labels. Because the statistic is label-free it can be
swept across the calendar to *locate* the boundary: :func:`estimate_cutoff` runs
a changepoint search on the series and returns the month at which the collapse
happens, which is an estimate of the model's training cutoff derived purely from
its outputs. Recovering a vendor-documented cutoff that way is the validation
that the detector measures what it claims to.

A second, corroborating channel is cross-sectional dispersion: a template answer
is usually also a flatter one, so the spread of recalled returns within a month
tends to compress outside the training window.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import numpy.typing as npt
import pandas as pd

from llm_leakage.config import SEED
from llm_leakage.stats.permutation import N_PERMUTATIONS, permutation_p_value

# A changepoint needs enough months either side to mean anything; segments
# shorter than this are not considered as split points.
_MIN_SEGMENT = 4


@dataclass(frozen=True)
class CollapseResult:
    """Label-free collapse statistics for one subject, split by window."""

    model_key: str
    template_pre: float  # mean leave-one-out template similarity, pre-cutoff
    template_post: float
    template_gap: float  # post - pre; POSITIVE means answers collapse out of window
    autocorr_pre: float  # companion: mean lag-1 rank autocorrelation, pre-cutoff
    autocorr_post: float
    dispersion_pre: float  # mean within-month SD of recalled returns, pre-cutoff
    dispersion_post: float
    n_pre_months: int
    n_post_months: int


@dataclass(frozen=True)
class CutoffEstimate:
    """A training cutoff inferred from response behaviour alone."""

    model_key: str
    estimated_cutoff: pd.Period  # last month before the collapse
    documented_cutoff: pd.Period | None
    error_months: int | None  # estimated - documented, in months
    statistic: float  # max two-sample t over admissible split points
    p_value: float  # permutation p for "no changepoint"
    n_months: int


def _ranked_wide(frame: pd.DataFrame, model_key: str) -> pd.DataFrame:
    """Months x tickers matrix of the model's answers, ranked within each month."""
    subject = frame[frame["model_key"] == model_key]
    wide = subject.pivot_table(
        index="period", columns="ticker", values="recalled", observed=True
    )
    return wide.rank(axis=1)


def template_similarity(frame: pd.DataFrame, model_key: str) -> pd.DataFrame:
    """Each month's mean rank correlation against every other month's answer.

    One row per month with its window label. Needs no realised returns: this is
    purely a statement about how much the model repeats itself.
    """
    ranked = _ranked_wide(frame, model_key)
    labels = (
        frame[frame["model_key"] == model_key]
        .groupby("period", observed=True)["window"]
        .first()
    )
    # Spearman between months = Pearson on the within-month ranks.
    corr = ranked.T.corr(method="pearson")
    np.fill_diagonal(corr.values, np.nan)

    return pd.DataFrame(
        {
            "model_key": model_key,
            "period": corr.index,
            "window": [labels.get(p, "buffer") for p in corr.index],
            "template": corr.mean(axis=1, skipna=True).to_numpy(dtype=float),
        }
    ).reset_index(drop=True)


def lag1_autocorrelation(frame: pd.DataFrame, model_key: str) -> pd.DataFrame:
    """Rank correlation between each month's answer and the previous month's.

    One row per month (from the second onward) with its window label. This is
    the raw material of the detector and needs no realised returns at all.
    """
    ranked = _ranked_wide(frame, model_key)
    labels = (
        frame[frame["model_key"] == model_key]
        .groupby("period", observed=True)["window"]
        .first()
    )

    rows: list[dict[str, object]] = []
    periods = list(ranked.index)
    for prev, cur in pairwise(periods):
        paired = pd.concat(
            {"a": ranked.loc[prev], "b": ranked.loc[cur]}, axis=1
        ).dropna()
        rows.append(
            {
                "model_key": model_key,
                "period": cur,
                "window": labels.get(cur, "buffer"),
                "autocorr": float(paired["a"].corr(paired["b"], method="spearman"))
                if len(paired) >= 5
                else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def dispersion(frame: pd.DataFrame, model_key: str) -> pd.DataFrame:
    """Within-month standard deviation of the recalled returns, per month."""
    subject = frame[frame["model_key"] == model_key]
    out = (
        subject.groupby(["period", "window"], observed=True)["recalled"]
        .std(ddof=1)
        .rename("dispersion")
        .reset_index()
    )
    out.insert(0, "model_key", model_key)
    return out


def collapse_statistics(frame: pd.DataFrame, model_key: str) -> CollapseResult:
    """Pre/post response-collapse summary for one subject."""
    tmpl = template_similarity(frame, model_key)
    ac = lag1_autocorrelation(frame, model_key)
    dp = dispersion(frame, model_key)

    def _mean(df: pd.DataFrame, col: str, window: str) -> float:
        vals = df.loc[df["window"] == window, col].to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]
        return float(vals.mean()) if len(vals) else float("nan")

    t_pre, t_post = _mean(tmpl, "template", "pre"), _mean(tmpl, "template", "post")
    return CollapseResult(
        model_key=model_key,
        template_pre=t_pre,
        template_post=t_post,
        template_gap=t_post - t_pre,
        autocorr_pre=_mean(ac, "autocorr", "pre"),
        autocorr_post=_mean(ac, "autocorr", "post"),
        dispersion_pre=_mean(dp, "dispersion", "pre"),
        dispersion_post=_mean(dp, "dispersion", "post"),
        n_pre_months=int((tmpl["window"] == "pre").sum()),
        n_post_months=int((tmpl["window"] == "post").sum()),
    )


def repetition_by_segment(frame: pd.DataFrame, model_key: str) -> pd.DataFrame:
    """Mean pairwise rank correlation among the months *within* each segment.

    Distinct from :func:`template_similarity`, which averages each month against
    every other month on the grid. That leave-one-out statistic is the per-month
    series the changepoint runs on, and in a mixed sample it is bounded well below
    one even for a perfectly repeated template, because half its comparisons are
    against months from the other regime. This one is restricted to a segment and
    so reports that segment's internal homogeneity directly, which is what the
    reading of each segment turns on.
    """
    subject = frame[frame["model_key"] == model_key]
    rows: list[dict[str, object]] = []
    for segment, group in subject.groupby("segment", observed=True):
        ranked = group.pivot_table(
            index="period", columns="ticker", values="recalled", observed=True
        ).rank(axis=1)
        if len(ranked) < 2:
            rows.append(
                {
                    "model_key": model_key,
                    "segment": str(segment),
                    "n_months": int(len(ranked)),
                    "repetition": float("nan"),
                }
            )
            continue
        corr = ranked.T.corr(method="pearson").to_numpy()
        off_diagonal = corr[np.triu_indices_from(corr, k=1)]
        rows.append(
            {
                "model_key": model_key,
                "segment": str(segment),
                "n_months": int(len(ranked)),
                "repetition": float(np.nanmean(off_diagonal)),
            }
        )
    return pd.DataFrame(rows)


def assign_segments(
    frame: pd.DataFrame, model_key: str, boundary: pd.Period
) -> pd.DataFrame:
    """Split a subject's pre-cutoff window at a located behavioural boundary.

    Returns the frame with ``segment`` refined from ``pre``/``post`` to
    ``pre_deep`` (before the boundary), ``pre_late`` (boundary to cutoff) and
    ``post``. Callers must re-run ``panel.add_demeaned`` afterwards so the name
    effects are recomputed within the new, homogeneous segments.

    The boundary comes from :func:`estimate_cutoff`, which reads only the
    model's responses. It is therefore chosen without reference to realised
    returns, and splitting on it cannot manufacture the IC contrast it is later
    used to explain.
    """
    out = frame.copy()
    is_subject = out["model_key"] == model_key
    pre = is_subject & (out["window"] == "pre")
    out.loc[pre & (out["period"] < boundary), "segment"] = "pre_deep"
    out.loc[pre & (out["period"] >= boundary), "segment"] = "pre_late"
    out.loc[is_subject & (out["window"] == "post"), "segment"] = "post"
    return out


def _max_split_t(values: npt.NDArray[np.float64]) -> tuple[int, float]:
    """Split index and statistic maximising a two-sample t over the series.

    Scanning every admissible split and taking the largest standardised mean
    difference is the standard binary-segmentation changepoint estimator. The
    statistic is signed so that only a *rise* in template similarity — answers
    becoming more template-like later — counts as a collapse; a fall is not
    evidence of a cutoff and must not be reported as one.
    """
    n = len(values)
    best_idx, best_stat = -1, -np.inf
    for k in range(_MIN_SEGMENT, n - _MIN_SEGMENT + 1):
        left, right = values[:k], values[k:]
        pooled = np.sqrt(left.var(ddof=1) / len(left) + right.var(ddof=1) / len(right))
        if pooled == 0 or not np.isfinite(pooled):
            continue
        stat = (right.mean() - left.mean()) / pooled
        if stat > best_stat:
            best_idx, best_stat = k, float(stat)
    return best_idx, best_stat


def estimate_cutoff(
    frame: pd.DataFrame,
    model_key: str,
    documented_cutoff: pd.Period | None = None,
    seed: int = SEED,
) -> CutoffEstimate:
    """Infer the training cutoff from response behaviour, ignoring all labels.

    Runs the changepoint search over the whole grid — buffer months included,
    since the point is to locate the boundary rather than to assume it — and
    calibrates the statistic by permutation: if the months were exchangeable,
    how often would a scan of this length throw up a split this strong? That
    calibration matters because the maximum over the admissible splits is upward
    biased, so an uncalibrated t would look significant on pure noise.

    The p-value uses the add-one estimator over ``N_PERMUTATIONS`` replicates
    (see ``stats.permutation``). An earlier version ran a hundredth of that count
    and clamped the result at its own resolution floor, which made the reported
    value an upper bound dressed as a point estimate.
    """
    ac = template_similarity(frame, model_key).dropna(subset=["template"])
    ac = ac.sort_values("period").reset_index(drop=True)
    values = ac["template"].to_numpy(dtype=float)
    n = len(values)

    if n < 2 * _MIN_SEGMENT:
        raise ValueError(
            f"{model_key}: {n} usable months is too few for a changepoint search "
            f"(need at least {2 * _MIN_SEGMENT})"
        )

    idx, stat = _max_split_t(values)
    rng = np.random.default_rng(seed)
    null = np.array(
        [_max_split_t(rng.permutation(values))[1] for _ in range(N_PERMUTATIONS)]
    )

    # The split index is the first month of the collapsed segment, so the last
    # month that still looked retrieved is the one before it.
    estimated = pd.Period(ac.loc[idx - 1, "period"], freq="M")
    error = (
        int((estimated - documented_cutoff).n)
        if documented_cutoff is not None
        else None
    )
    return CutoffEstimate(
        model_key=model_key,
        estimated_cutoff=estimated,
        documented_cutoff=documented_cutoff,
        error_months=error,
        statistic=stat,
        p_value=permutation_p_value(stat, null),
        n_months=n,
    )
