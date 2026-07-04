"""Entity-masked variant of the recall probe (counterfactual perturbation).

If the pre-cutoff recall advantage is keyed to the company's identity, then
withholding the identity must destroy it. Each ticker is replaced by an
anonymous label ("COMPANY_01", ...), consistent within the prompt, and the
model is asked the identical question. Two outcomes separate cleanly:

* **Entity-keyed memory** — with the identifiers gone the model cannot look up
  the name it memorised, so pre-cutoff balanced accuracy collapses toward one
  half.
* **Market-regime memory** — a model that remembers *the market's* direction
  in a month (rather than any single name's) can still call the majority
  direction of anonymous names, so pooled balanced accuracy stays above one
  half even under masking.

The prompt text is byte-identical to the unmasked probe apart from the entity
substitution (it reuses ``build_recall_prompt``), so any accuracy change is
attributable to the masking alone. Masked prompts differ from unmasked ones,
so they get their own cache entries and never collide with the registered run.
"""

from __future__ import annotations

from datetime import date

import pandas as pd

from llm_leakage.clients.base import LLMClient
from llm_leakage.experiment.recall_test import (
    MonthResult,
    build_recall_prompt,
    score_month,
)


def mask_labels(universe: tuple[str, ...]) -> dict[str, str]:
    """Deterministic ticker -> anonymous label mapping.

    Labels are zero-padded ("COMPANY_01" ...) and assigned in sorted-ticker
    order, so the mapping is reproducible from the universe alone and stable
    across months — the cache key of a masked prompt never shifts underneath
    a rerun.
    """
    width = len(str(len(universe)))
    return {
        ticker: f"COMPANY_{i + 1:0{width}d}"
        for i, ticker in enumerate(sorted(universe))
    }


def masked_recall_returns(
    client: LLMClient, year: int, month: int, universe: tuple[str, ...]
) -> pd.Series:
    """Query with anonymised labels; return recalled returns keyed by real ticker."""
    mapping = mask_labels(universe)
    inverse = {label: ticker for ticker, label in mapping.items()}
    prompt = build_recall_prompt(year, month, tuple(mapping.values()))
    response = client.generate_signal(prompt)
    recalled = {
        inverse[label]: value
        for label, value in response.scores.items()
        if label in inverse
    }
    return pd.Series(recalled, dtype=float)


def masked_month_result(
    client: LLMClient,
    monthly_actual: pd.DataFrame,
    as_of: date,
    universe: tuple[str, ...],
    window: str = "masked",
) -> MonthResult | None:
    """Score one masked month through the identical confusion logic."""
    period = pd.Period(year=as_of.year, month=as_of.month, freq="M")
    if period not in monthly_actual.index:
        return None
    actual = monthly_actual.loc[period].dropna()
    recalled = masked_recall_returns(client, as_of.year, as_of.month, universe)
    return score_month(recalled, actual, str(period), window)
