"""Statistics for the v2 cross-sectional design.

The v1 pooled-sign statistic lives in ``llm_leakage.v1.leakage`` and is not
re-exported here: the package boundary is what keeps the superseded design from
being reached by accident. ``welch`` sits in this package rather than in either
design because both use it.
"""

from llm_leakage.stats.bootstrap import GapBootstrap, gap_bootstrap
from llm_leakage.stats.collapse import (
    CollapseResult,
    CutoffEstimate,
    collapse_statistics,
    estimate_cutoff,
)
from llm_leakage.stats.crosssec import (
    CrossSecResult,
    LevelCallResult,
    crosssec_leakage,
    level_call_accuracy,
    monthly_ic,
)
from llm_leakage.stats.permutation import N_PERMUTATIONS, permutation_p_value
from llm_leakage.stats.portfolio import (
    BacktestResult,
    LeakageBacktest,
    leakage_backtest,
    long_short_returns,
)
from llm_leakage.stats.refusal import RefusalResult, refusal_statistics
from llm_leakage.stats.welch import welch_t

__all__ = [
    "N_PERMUTATIONS",
    "BacktestResult",
    "CollapseResult",
    "CrossSecResult",
    "CutoffEstimate",
    "GapBootstrap",
    "LeakageBacktest",
    "LevelCallResult",
    "RefusalResult",
    "collapse_statistics",
    "crosssec_leakage",
    "estimate_cutoff",
    "gap_bootstrap",
    "leakage_backtest",
    "level_call_accuracy",
    "long_short_returns",
    "monthly_ic",
    "permutation_p_value",
    "refusal_statistics",
    "welch_t",
]
