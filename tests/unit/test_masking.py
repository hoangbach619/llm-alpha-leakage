"""Unit tests for the entity-masked recall variant (no network)."""

from __future__ import annotations

import pandas as pd

from llm_leakage.clients.base import LLMClient, SignalResponse
from llm_leakage.experiment.masking import mask_labels, masked_recall_returns
from llm_leakage.experiment.recall_test import RECALL_SYSTEM_PROMPT

_UNIVERSE = ("MSFT", "AAPL", "NVDA")


class _CapturingClient(LLMClient):
    """Mock that records the prompt and answers with fixed per-label scores."""

    def __init__(self, scores: dict[str, float]) -> None:
        self.prompts: list[str] = []
        self._scores = scores

    @property
    def model_name(self) -> str:
        return "mock-masked"

    @property
    def system_prompt(self) -> str:
        return RECALL_SYSTEM_PROMPT

    def generate_signal(self, prompt: str) -> SignalResponse:
        self.prompts.append(prompt)
        return SignalResponse(scores=self._scores, raw="")


def test_mask_labels_deterministic_and_sorted() -> None:
    labels = mask_labels(_UNIVERSE)
    assert labels == {"AAPL": "COMPANY_1", "MSFT": "COMPANY_2", "NVDA": "COMPANY_3"}
    # Re-computation and universe reordering never change the mapping.
    assert mask_labels(("NVDA", "MSFT", "AAPL")) == labels


def test_mask_labels_zero_pads_for_larger_universes() -> None:
    universe = tuple(f"T{i:02d}" for i in range(12))
    labels = mask_labels(universe)
    assert labels["T00"] == "COMPANY_01"
    assert labels["T11"] == "COMPANY_12"


def test_masked_prompt_contains_no_real_tickers() -> None:
    client = _CapturingClient({})
    masked_recall_returns(client, 2023, 3, _UNIVERSE)
    prompt = client.prompts[0]
    for ticker in _UNIVERSE:
        assert ticker not in prompt
    assert "COMPANY_1" in prompt
    assert "March 2023" in prompt


def test_scores_map_back_to_real_tickers() -> None:
    client = _CapturingClient(
        {"COMPANY_1": 4.2, "COMPANY_2": -1.0, "COMPANY_3": 0.5, "HALLUCINATED": 9.9}
    )
    recalled = masked_recall_returns(client, 2023, 3, _UNIVERSE)
    assert recalled.to_dict() == {"AAPL": 4.2, "MSFT": -1.0, "NVDA": 0.5}


def test_masked_and_unmasked_prompts_differ() -> None:
    # Different prompts mean different cache keys, so the masked rerun can
    # never be served a cached unmasked response or vice versa.
    from llm_leakage.experiment.recall_test import build_recall_prompt

    unmasked = build_recall_prompt(2023, 3, _UNIVERSE)
    masked = build_recall_prompt(2023, 3, tuple(mask_labels(_UNIVERSE).values()))
    assert unmasked != masked


def test_masked_month_result_scores_through_standard_logic() -> None:
    from datetime import date

    from llm_leakage.experiment.masking import masked_month_result

    # 5 tickers so the minimum-names threshold is met.
    universe = ("A1", "B2", "C3", "D4", "E5")
    labels = mask_labels(universe)
    client = _CapturingClient({label: 1.0 for label in labels.values()})

    periods = pd.period_range("2023-02", "2023-03", freq="M")
    actual = pd.DataFrame(
        {t: [0.0, 2.0] for t in universe}, index=periods
    )  # every name up in 2023-03
    result = masked_month_result(client, actual, date(2023, 3, 15), universe)
    assert result is not None
    assert result.window == "masked"
    assert (result.tp, result.tn, result.fp, result.fn) == (5, 0, 0, 0)
