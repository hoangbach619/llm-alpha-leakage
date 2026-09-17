"""The grid's window labelling is what makes every subject comparable."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from llm_leakage.grid import Grid, load_grid


def _grid(**kw: object) -> Grid:
    base = dict(
        universe=("AAPL", "MSFT"),
        first_month=pd.Period("2021-10", freq="M"),
        last_month=pd.Period("2026-04", freq="M"),
        buffer_months=3,
        seed=42,
    )
    base.update(kw)
    return Grid(**base)  # type: ignore[arg-type]


def test_window_boundaries_are_exclusive_of_the_buffer() -> None:
    g = _grid()
    cutoff = date(2023, 12, 31)
    assert g.window_for(pd.Period("2023-09", freq="M"), cutoff) == "pre"
    assert g.window_for(pd.Period("2023-10", freq="M"), cutoff) == "buffer"
    assert g.window_for(pd.Period("2023-12", freq="M"), cutoff) == "buffer"
    assert g.window_for(pd.Period("2024-03", freq="M"), cutoff) == "buffer"
    assert g.window_for(pd.Period("2024-04", freq="M"), cutoff) == "post"


def test_grid_reproduces_the_v1_hand_written_windows() -> None:
    """v2 derives windows that v1 registered by hand; they must agree exactly.

    If this fails, the v1 and v2 numbers are no longer computed on the same
    months and the two designs cannot be compared.
    """
    g = load_grid("configs/grid.yaml")
    cutoff = date(2023, 12, 31)
    pre, post = g.months_for(cutoff, "pre"), g.months_for(cutoff, "post")
    assert (len(pre), str(pre[0]), str(pre[-1])) == (24, "2021-10", "2023-09")
    assert (len(post), str(post[0]), str(post[-1])) == (25, "2024-04", "2026-04")


def test_staggered_cutoffs_produce_disagreeing_labels() -> None:
    """The DiD has nothing to identify unless some month is treated for one
    subject and control for another."""
    g = load_grid("configs/grid.yaml")
    early, late = date(2023, 12, 31), date(2025, 1, 31)
    disagree = [
        m
        for m in g.months
        if {g.window_for(m, early), g.window_for(m, late)} == {"pre", "post"}
    ]
    assert disagree, "no within-month treatment variation across these cutoffs"


@pytest.mark.parametrize(
    "kw",
    [
        {"universe": ()},
        {"universe": ("AAPL", "AAPL")},
        {"buffer_months": -1},
        {"last_month": pd.Period("2020-01", freq="M")},
    ],
)
def test_invalid_grids_are_rejected(kw: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        _grid(**kw).validate()
