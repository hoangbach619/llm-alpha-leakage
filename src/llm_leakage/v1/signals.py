"""Turn a prediction date and tradeable universe into a model signal.

The prompt is deliberately spare and identical in structure across dates: the
only thing that varies is the date and the ticker list, so any pre/post-cutoff
difference in skill is attributable to the model, not to prompt drift.
"""

from __future__ import annotations

from datetime import date

import pandas as pd

from llm_leakage.clients.base import LLMClient


def build_prompt(as_of: date, tickers: list[str], horizon_days: int) -> str:
    """Construct the cross-sectional directional prompt for one date.

    Tickers are sorted so the prompt — and therefore the response cache key — is
    invariant to universe ordering.
    """
    ticker_list = ", ".join(sorted(tickers))
    return (
        f"As of {as_of.isoformat()}, rank the following US large-cap stocks by "
        f"their expected log return over the next {horizon_days} calendar days. "
        f"Assign each a conviction score where larger is more bullish.\n"
        f"Tickers: {ticker_list}"
    )


def signal_series(
    client: LLMClient,
    as_of: date,
    tickers: list[str],
    horizon_days: int,
) -> pd.Series:
    """Query the model and return scores indexed by ticker.

    Only tickers that were both requested and returned are kept, so a model that
    hallucinates an out-of-universe name cannot contaminate the cross-section.
    """
    prompt = build_prompt(as_of, tickers, horizon_days)
    response = client.generate_signal(prompt)
    requested = set(tickers)
    scores = {t: v for t, v in response.scores.items() if t in requested}
    return pd.Series(scores, dtype=float)
