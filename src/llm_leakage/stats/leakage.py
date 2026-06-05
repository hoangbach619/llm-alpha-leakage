"""The first leakage statistic: IC_pre, IC_post and inference on their gap.

Logic of the test: a model that genuinely forecasts returns should score a
similar information coefficient before and after its training cutoff. A model
that is *remembering* past outcomes will look skilful only on pre-cutoff dates,
so IC_pre minus IC_post is positive.

Two inferences on that gap are reported, because each has a different failure
mode:

* a Welch (unequal-variance) two-sample t-test, which is simple but assumes the
  per-date ICs are independent; and
* a moving-block bootstrap on the per-date IC series, which resamples blocks of
  consecutive dates and so stays valid under the serial dependence that monthly
  sampling can induce. The naive Welch t overstates significance when the ICs
  are autocorrelated; the bootstrap CI/p-value is the more honest read.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd
from statsmodels.stats.weightstats import ttest_ind

from llm_leakage.config import SEED

# Below this many paired names a cross-sectional rank correlation is too noisy to
# trust, so the date contributes no IC rather than a spurious one.
_MIN_CROSS_SECTION = 5

# Bootstrap defaults. The block length (~ n**(1/3) for these monthly series)
# preserves short-range serial dependence; the replicate count is large enough
# that the percentile CI is stable to the reported precision. Seeded for an
# exactly reproducible interval.
_BOOTSTRAP_N_REP = 10_000
_BOOTSTRAP_BLOCK_LENGTH = 3


@dataclass(frozen=True)
class LeakageResult:
    """Outcome of the in-window versus out-of-window comparison."""

    ic_pre: float  # mean IC over pre-cutoff (memorisation-possible) dates
    ic_post: float  # mean IC over post-cutoff (genuine OOS) dates
    welch_t: float  # t-stat on (pre - post); large positive => leakage
    p_value: float  # two-sided p-value for that t-stat
    n_pre: int
    n_post: int
    gap: float  # ic_pre - ic_post; the headline leakage estimate
    boot_ci_low: float  # 2.5th percentile of the bootstrapped gap
    boot_ci_high: float  # 97.5th percentile of the bootstrapped gap
    boot_p_value: float  # two-sided block-bootstrap p-value for gap == 0
    boot_block_length: int
    boot_n_rep: int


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


def _block_bootstrap_means(
    values: npt.NDArray[np.float64],
    n_rep: int,
    block_length: int,
    rng: np.random.Generator,
) -> npt.NDArray[np.float64]:
    """Means of ``n_rep`` moving-block resamples of a 1-D series.

    Each resample is built from ceil(n / L) blocks of L consecutive observations
    drawn (with replacement) from all length-L windows of the series, then
    trimmed back to length n. Sampling whole blocks rather than single points is
    what preserves the short-range autocorrelation the Welch t ignores.
    """
    n = len(values)
    length = max(1, min(block_length, n))
    n_blocks = -(-n // length)  # ceil division
    max_start = n - length
    starts = rng.integers(0, max_start + 1, size=(n_rep, n_blocks))
    offsets = np.arange(length)
    index = (starts[:, :, None] + offsets[None, None, :]).reshape(
        n_rep, n_blocks * length
    )[:, :n]
    return np.asarray(values[index].mean(axis=1), dtype=np.float64)


def block_bootstrap_gap(
    pre: list[float],
    post: list[float],
    *,
    n_rep: int = _BOOTSTRAP_N_REP,
    block_length: int = _BOOTSTRAP_BLOCK_LENGTH,
    seed: int = SEED,
) -> tuple[float, float, float]:
    """Block-bootstrap a 95% CI and two-sided p-value for ``mean(pre) - mean(post)``.

    The pre- and post-cutoff IC series are resampled independently (they are
    distinct, non-overlapping stretches of calendar time). Returns
    ``(ci_low, ci_high, p_value)`` where the CI is the 2.5/97.5 percentile
    interval of the bootstrapped gap and the p-value is the two-sided percentile
    p for the null gap == 0, i.e. ``2 * min(P(gap* <= 0), P(gap* >= 0))``.
    """
    rng = np.random.default_rng(seed)
    pre_arr = np.asarray(pre, dtype=np.float64)
    post_arr = np.asarray(post, dtype=np.float64)

    pre_means = _block_bootstrap_means(pre_arr, n_rep, block_length, rng)
    post_means = _block_bootstrap_means(post_arr, n_rep, block_length, rng)
    gaps = pre_means - post_means

    ci_low, ci_high = (float(x) for x in np.percentile(gaps, [2.5, 97.5]))
    prop_le = float(np.mean(gaps <= 0.0))
    prop_ge = float(np.mean(gaps >= 0.0))
    p_value = min(1.0, 2.0 * min(prop_le, prop_ge))
    return ci_low, ci_high, p_value


def leakage_statistic(
    ic_pre: list[float],
    ic_post: list[float],
    *,
    n_rep: int = _BOOTSTRAP_N_REP,
    block_length: int = _BOOTSTRAP_BLOCK_LENGTH,
    seed: int = SEED,
) -> LeakageResult:
    """Aggregate per-date ICs into the headline leakage result.

    ``ic_pre`` / ``ic_post`` must be in chronological order so the block
    bootstrap resamples genuinely contiguous stretches; NaN dates are dropped
    but the surviving order is preserved.
    """
    pre = [x for x in ic_pre if pd.notna(x)]
    post = [x for x in ic_post if pd.notna(x)]
    if not pre or not post:
        raise ValueError("need at least one valid IC in each window")

    ic_pre_mean = float(pd.Series(pre).mean())
    ic_post_mean = float(pd.Series(post).mean())
    tstat, pval = welch_t(pre, post)
    ci_low, ci_high, boot_p = block_bootstrap_gap(
        pre, post, n_rep=n_rep, block_length=block_length, seed=seed
    )
    return LeakageResult(
        ic_pre=ic_pre_mean,
        ic_post=ic_post_mean,
        welch_t=tstat,
        p_value=pval,
        n_pre=len(pre),
        n_post=len(post),
        gap=ic_pre_mean - ic_post_mean,
        boot_ci_low=ci_low,
        boot_ci_high=ci_high,
        boot_p_value=boot_p,
        boot_block_length=block_length,
        boot_n_rep=n_rep,
    )
