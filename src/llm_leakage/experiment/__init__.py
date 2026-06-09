"""Signal generation, the IC leakage test (test 1) and the recall probe (test 2)."""

from llm_leakage.experiment.core_test import DateResult, run_leakage_test
from llm_leakage.experiment.recall_test import (
    MonthResult,
    RecallResult,
    compare_windows,
    metric_by_bucket,
    permutation_pvalue,
    run_recall_test,
)
from llm_leakage.experiment.signals import build_prompt, signal_series

__all__ = [
    "build_prompt",
    "signal_series",
    "run_leakage_test",
    "DateResult",
    "run_recall_test",
    "RecallResult",
    "MonthResult",
    "compare_windows",
    "permutation_pvalue",
    "metric_by_bucket",
]
