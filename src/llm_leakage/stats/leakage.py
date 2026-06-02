"""The first leakage statistic: IC_pre, IC_post and a Welch t on the gap.

Logic of the test: a model that genuinely forecasts returns should score a
similar information coefficient before and after its training cutoff. A model
that is *remembering* past outcomes will look skilful only on pre-cutoff dates,
so IC_pre minus IC_post is positive. The Welch t-statistic asks whether that gap
is larger than sampling noise, using unequal variances because the two date
samples have no reason to share a spread.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from statsmodels.stats.weightstats import ttest_ind

# Below this many paired names a cross-sectional rank correlation is too noisy to
# trust, so the date contributes no IC rather than a spurious one.
_MIN_CROSS_SECTION = 5


@dataclass(frozen=True)
class LeakageResult:
    """Outcome of the in-window versus out-of-window comparison."""

    ic_pre: float  # mean IC over pre-cutoff (memorisation-possible) dates
    ic_post: float  # mean IC over post-cutoff (genuine OOS) dates
    welch_t: float  # t-stat on (pre - post); large positive => leakage
    p_value: float  # two-sided p-value for that t-stat
    n_pre: int
    n_post: int


def information_coefficient(signal: pd.Series, forward_return: pd.Series) -> float:
    """Cross-sectional Spearman rank correlation for one date.

    Spearman (rank) rather than Pearson: the signal's scale is arbitrary and we
    only claim the model orders names, not that it predicts magnitudes. Returns
    NaN when too few names overlap to be meaningful.
    """
    paired = pd.concat(
        {"signal": signal, "fwd": forward_return}, axis=1
    ).dropna()
    if len(paired) < _MIN_CROSS_SECTION:
        return float("nan")
    return float(paired["signal"].corr(paired["fwd"], method="spearman"))


def welch_t(pre: list[float], post: list[float]) -> tuple[float, float]:
    """Welch (unequal-variance) two-sample t-test on (pre - post).

    Returns (t-statistic, two-sided p-value). A positive t means the pre-cutoff
    IC exceeds the post-cutoff IC — the direction memorisation predicts.
    """
    tstat, pval, _ = ttest_ind(pre, post, alternative="two-sided", usevar="unequal")
    return float(tstat), float(pval)


def leakage_statistic(
    ic_pre: list[float], ic_post: list[float]
) -> LeakageResult:
    """Aggregate per-date ICs into the headline leakage result."""
    pre = [x for x in ic_pre if pd.notna(x)]
    post = [x for x in ic_post if pd.notna(x)]
    if not pre or not post:
        raise ValueError("need at least one valid IC in each window")

    tstat, pval = welch_t(pre, post)
    return LeakageResult(
        ic_pre=float(pd.Series(pre).mean()),
        ic_post=float(pd.Series(post).mean()),
        welch_t=tstat,
        p_value=pval,
        n_pre=len(pre),
        n_post=len(post),
    )
