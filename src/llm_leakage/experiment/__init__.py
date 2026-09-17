"""The v2 experiment layer: the probe, the ablations and the cross-model design.

``recall_test`` is shared. It defines the probe and its prompt, which both
designs query, and the v1 scoring functions that operate on the responses. The
v1-only experiments were moved to ``llm_leakage.v1``.
"""

from llm_leakage.experiment.ablations import (
    CounterfactualResult,
    CounterfactualSharpe,
    counterfactual_date,
    counterfactual_sharpe,
)
from llm_leakage.experiment.did import (
    DiDResult,
    build_did_frame,
    did_estimate,
    event_study,
    placebo_cutoff_null,
)
from llm_leakage.experiment.recall_test import (
    RECALL_SYSTEM_PROMPT,
    actual_monthly_returns,
    build_recall_prompt,
    recalled_returns,
)

__all__ = [
    "RECALL_SYSTEM_PROMPT",
    "CounterfactualResult",
    "CounterfactualSharpe",
    "DiDResult",
    "actual_monthly_returns",
    "build_did_frame",
    "build_recall_prompt",
    "counterfactual_date",
    "counterfactual_sharpe",
    "did_estimate",
    "event_study",
    "placebo_cutoff_null",
    "recalled_returns",
]
