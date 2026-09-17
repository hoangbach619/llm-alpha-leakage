"""The shared evaluation grid: one calendar, every model.

v1 gave each model its own pre/post date lists, derived from its own cutoff.
That is fine for a single-subject pre/post contrast but it makes models
non-comparable: Llama 3.3's post window and Llama 4 Scout's pre window are
different months, so any difference between the two models is confounded with
the difference between the periods they were scored on.

v2 inverts the design. Every subject is scored on the *same* month grid, and
each subject's treatment label (pre-cutoff / buffer / post-cutoff) is derived
from its own documented cutoff. Because the subjects' cutoffs are staggered, a
single calendar month is "memorisation possible" for one model and "genuine
out-of-sample" for another. That is what turns the pre/post contrast into a
difference-in-differences: the month effect ("2022 was simply an easier year to
rank") is absorbed by month fixed effects, and the leakage estimate is
identified off the staggered cutoffs rather than off a comparison of calendar
periods.

The grid is the pre-registration. It fixes the universe and the month range
before any subject is run, so a model cannot be scored on a window chosen after
its results were seen.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Literal

import pandas as pd
import yaml

from llm_leakage.config import SEED

Window = Literal["pre", "buffer", "post"]


@dataclass(frozen=True)
class Grid:
    """The locked evaluation grid shared by every subject."""

    universe: tuple[str, ...]
    first_month: pd.Period
    last_month: pd.Period
    buffer_months: int
    seed: int

    def validate(self) -> None:
        """Reject a grid that is internally inconsistent, before any run starts."""
        if not self.universe:
            raise ValueError("universe is empty")
        if len(set(self.universe)) != len(self.universe):
            raise ValueError("universe contains duplicate tickers")
        if self.last_month <= self.first_month:
            raise ValueError("last_month must be after first_month")
        if self.buffer_months < 0:
            raise ValueError("buffer_months must be non-negative")

    @property
    def months(self) -> tuple[pd.Period, ...]:
        """Every month on the grid, chronologically."""
        return tuple(pd.period_range(self.first_month, self.last_month, freq="M"))

    def window_for(self, month: pd.Period, cutoff: date) -> Window:
        """Label one month relative to one model's cutoff.

        A month is ``pre`` only if it ends at least ``buffer_months`` before the
        cutoff month, and ``post`` only if it starts at least ``buffer_months``
        after it. Months inside the buffer are ``buffer`` and carry no claim:
        vendors document cutoffs to month precision at best, and data about a
        month keeps being written for months afterwards, so the boundary is a
        band rather than a line.
        """
        cutoff_month = pd.Period(cutoff, freq="M")
        if month <= cutoff_month - self.buffer_months:
            return "pre"
        if month >= cutoff_month + self.buffer_months + 1:
            return "post"
        return "buffer"

    def months_for(self, cutoff: date, window: Window) -> tuple[pd.Period, ...]:
        """Grid months carrying ``window`` for a model with this ``cutoff``."""
        return tuple(m for m in self.months if self.window_for(m, cutoff) == window)


def load_grid(path: str | Path) -> Grid:
    """Load and validate the pre-registered evaluation grid."""
    raw = yaml.safe_load(Path(path).read_text())
    grid = Grid(
        universe=tuple(raw["universe"]),
        first_month=pd.Period(str(raw["first_month"]), freq="M"),
        last_month=pd.Period(str(raw["last_month"]), freq="M"),
        buffer_months=int(raw["buffer_months"]),
        seed=int(raw.get("seed", SEED)),
    )
    grid.validate()
    return grid
