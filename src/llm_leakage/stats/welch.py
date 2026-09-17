"""Welch's two-sample t-test, shared by the v1 and v2 statistics.

Lifted out of ``stats/leakage.py`` so that the v1 surface, now under
``llm_leakage.v1``, does not have to import from a v2 module and the v2
statistics do not have to import from a legacy one. The implementation is
unchanged.

The test assumes the two samples are independent, which monthly information
coefficients are not. It is reported throughout as an equal-weight-per-period
companion to the moving-block bootstrap, never as the primary inference.
"""

from __future__ import annotations

from statsmodels.stats.weightstats import ttest_ind


def welch_t(pre: list[float], post: list[float]) -> tuple[float, float]:
    """Welch (unequal-variance) two-sample t-test on (pre - post).

    Returns (t-statistic, two-sided p-value). A positive t means the pre-cutoff
    IC exceeds the post-cutoff IC — the direction memorisation predicts.
    """
    tstat, pval, _ = ttest_ind(pre, post, alternative="two-sided", usevar="unequal")
    return float(tstat), float(pval)
