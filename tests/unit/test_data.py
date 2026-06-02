"""Unit tests for the point-in-time data layer (no network)."""

from __future__ import annotations

import math
from datetime import date

import numpy as np
import pandas as pd

from llm_leakage.data.prices import (
    available_from_mask,
    forward_log_return,
    log_returns,
)
from llm_leakage.data.universe import tradeable_on


def _synthetic_prices() -> pd.DataFrame:
    # NEW lists late: its early rows are NaN, exercising the survivorship mask.
    idx = pd.to_datetime(
        ["2021-01-04", "2021-01-05", "2021-01-06", "2021-01-07", "2021-01-08"]
    )
    return pd.DataFrame(
        {
            "OLD": [100.0, 101.0, 102.0, 103.0, 104.0],
            "NEW": [np.nan, np.nan, 50.0, 51.0, 52.0],
        },
        index=idx,
    )


def test_log_returns_no_fill() -> None:
    prices = _synthetic_prices()
    rets = log_returns(prices)
    # First row is always NaN (no prior price); NEW stays NaN until it lists.
    assert math.isnan(rets["OLD"].iloc[0])
    assert math.isnan(rets["NEW"].iloc[0])
    assert math.isnan(rets["NEW"].iloc[2])  # first real NEW price => no return yet
    assert math.isclose(rets["OLD"].iloc[1], math.log(101.0 / 100.0))


def test_available_from_mask() -> None:
    mask = available_from_mask(_synthetic_prices())
    assert mask["OLD"] == pd.Timestamp("2021-01-04")
    assert mask["NEW"] == pd.Timestamp("2021-01-06")


def test_tradeable_on_excludes_unlisted() -> None:
    mask = available_from_mask(_synthetic_prices())
    universe = ("OLD", "NEW")
    # Before NEW lists, only OLD is tradeable — no backfilled membership.
    assert tradeable_on(date(2021, 1, 5), universe, mask) == ["OLD"]
    assert sorted(tradeable_on(date(2021, 1, 6), universe, mask)) == ["NEW", "OLD"]


def test_forward_log_return_snaps_forward() -> None:
    prices = _synthetic_prices()
    # Horizon of 2 calendar days from a Monday lands inside the trading week.
    fwd = forward_log_return(prices, date(2021, 1, 4), horizon_days=2)
    assert math.isclose(fwd["OLD"], math.log(102.0 / 100.0))
