"""The (model, month, ticker) panel that every v2 statistic is computed from.

v1 scored the recall probe by pooling every (ticker, month) pair in a window
into one confusion matrix and reading off directional accuracy. That pooling is
what hid the result. A pooled sign score mixes two very different things:

* the **level** call — whether the model says the market rose that month, which
  is shared by all 50 names and is mostly a stale "stocks go up" prior; and
* the **cross-section** — how the model orders the 50 names *within* the month,
  which is the only component that can become alpha in a long-short book.

Pooling adds them and reports the sum. This module keeps them apart by building
a tidy panel and carrying, alongside each raw number, its month-demeaned and
month-and-ticker-demeaned counterparts:

``recalled``/``actual``
    the raw recalled and realised monthly returns, in percent.
``*_xs``
    demeaned within (model, month). Removes the market: what survives is the
    purely cross-sectional bet, exactly what a dollar-neutral book holds.
``*_2w``
    additionally demeaned within (model, segment, ticker). Removes each name's
    own average, so a model that simply likes NVDA every month scores zero. What
    survives is *month-specific* deviation — the part that can only come from
    remembering that particular month.

The ``segment`` that name effects are removed within is the subtlest choice in
this module, and getting it wrong inverts a conclusion. Demeaning names over a
whole pre-cutoff window fails whenever the model's behaviour is not homogeneous
across that window: if it answers erratically early on and then settles into a
near-constant template later, the ticker means are dominated by the erratic
early months and barely touch the template months, which survive demeaning and
are then misread as month-specific recall. That is not hypothetical — it is
exactly what the registered subject does, and the window-level estimator scores
its template period at IC +0.18 where the segment-local estimator scores it at
+0.00.

``segment`` therefore defaults to the window label but is a column in its own
right, so a caller that has located a behavioural regime change (see
``stats.collapse.assign_segments``) can demean within genuinely homogeneous
stretches. The segment-local estimator is the conservative one and is what the
headline numbers use.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date

import pandas as pd

from llm_leakage.clients.base import LLMClient, ModelRefusal
from llm_leakage.experiment.recall_test import actual_monthly_returns, recalled_returns
from llm_leakage.grid import Grid

# The tidy schema every downstream statistic expects.
PANEL_COLUMNS = (
    "model_key",
    "period",
    "ticker",
    "window",
    "segment",
    "recalled",
    "actual",
)


def build_panel(
    client: LLMClient,
    grid: Grid,
    cutoff: date,
    model_key: str,
    adj_close: pd.DataFrame,
    months: Iterable[pd.Period] | None = None,
) -> pd.DataFrame:
    """Query one subject across the grid and join realised monthly returns.

    ``months`` defaults to the whole grid. Buffer months are queried and kept —
    they are excluded by the statistics that need a clean boundary, but the
    label-free collapse detector reads straight through the buffer, which is the
    point of it.
    """
    actual = actual_monthly_returns(adj_close)
    wanted = tuple(months) if months is not None else grid.months

    rows: list[dict[str, object]] = []
    refusals: list[pd.Period] = []
    for month in wanted:
        window = grid.window_for(month, cutoff)
        try:
            recalled = recalled_returns(client, month.year, month.month, grid.universe)
        except ModelRefusal:
            # The model said it does not know. That is a measurement, not a
            # failure: it is recorded and the sweep continues, so one refused
            # month cannot abort a run or silently vanish from the coverage.
            refusals.append(month)
            continue
        for ticker, value in recalled.items():
            rows.append(
                {
                    "model_key": model_key,
                    "period": month,
                    "ticker": str(ticker),
                    "window": window,
                    # Defaults to the window; refined in place once a regime
                    # change has been located from the responses themselves.
                    "segment": window,
                    "recalled": float(value),
                    "actual": float(actual.at[month, ticker])
                    if month in actual.index and ticker in actual.columns
                    else float("nan"),
                }
            )

    frame = pd.DataFrame(rows, columns=list(PANEL_COLUMNS))
    frame = add_demeaned(frame.dropna(subset=["actual"]).reset_index(drop=True))
    frame.attrs["refused_months"] = [str(m) for m in refusals]
    frame.attrs["refused_windows"] = [grid.window_for(m, cutoff) for m in refusals]
    return frame


def add_demeaned(frame: pd.DataFrame) -> pd.DataFrame:
    """Attach the month-demeaned and month-and-ticker-demeaned columns.

    Separated from :func:`build_panel` so a panel assembled any other way — a
    masking rerun, a framing ablation, a concatenation of several subjects — is
    demeaned by exactly the same rule.
    """
    out = frame.copy()
    if "segment" not in out.columns:
        out["segment"] = out["window"]

    by_month = out.groupby(["model_key", "period"], observed=True)
    for col in ("recalled", "actual"):
        out[f"{col}_xs"] = out[col] - by_month[col].transform("mean")

    # Name effects are removed within a segment, which never spans the cutoff,
    # so a pre-cutoff name effect can never be subtracted out of a post-cutoff
    # observation.
    by_name = out.groupby(["model_key", "segment", "ticker"], observed=True)
    for col in ("recalled", "actual"):
        out[f"{col}_2w"] = out[f"{col}_xs"] - by_name[f"{col}_xs"].transform("mean")
    return out


def coverage(frame: pd.DataFrame) -> pd.DataFrame:
    """Months and name-counts present per subject and window — a run's receipt."""
    return (
        frame.groupby(["model_key", "window"], observed=True)
        .agg(
            n_months=("period", "nunique"),
            n_pairs=("ticker", "size"),
            first_month=("period", "min"),
            last_month=("period", "max"),
        )
        .reset_index()
    )
