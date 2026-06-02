"""Point-in-time universe membership.

Survivorship bias creeps in when a ticker is judged "in the universe" using
information from after the prediction date — e.g. assuming a company that IPO'd
in 2024 was investable in 2021. Membership here is decided purely from the
first date a real price exists for each ticker (the available_from mask), so a
cross-section only ever contains names that actually traded on that day.
"""

from __future__ import annotations

from datetime import date

import pandas as pd


def tradeable_on(
    as_of: date,
    universe: tuple[str, ...],
    available_from: pd.Series,
) -> list[str]:
    """Subset of `universe` that had traded on or before `as_of`.

    `available_from` maps ticker -> first available price date. A ticker missing
    from the mask (no price history at all) is excluded rather than assumed.
    """
    as_of_ts = pd.Timestamp(as_of)
    tradeable: list[str] = []
    for ticker in universe:
        first = available_from.get(ticker)
        if first is not None and pd.notna(first) and pd.Timestamp(first) <= as_of_ts:
            tradeable.append(ticker)
    return tradeable
