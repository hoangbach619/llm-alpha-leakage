"""Refusal as a contamination detector — the model saying so itself.

The template-collapse detector infers "no data here" from the *shape* of an
answer. Some models skip the inference and tell you outright: asked to recall a
month past its training cutoff, gpt-oss-120b replies that it does not have the
figures, rather than inventing them. Its refusal rate across the grid is 7%
inside the training window, 83% in the buffer and 100% outside — a boundary
declared by the model, needing no prices, no scoring and no changepoint search.

That makes refusal the third, and most direct, label-free channel. It also
carries the practical point of the whole benchmark. A model that refuses cannot
be used to build a contaminated backtest: there is nothing to backtest. The
danger is entirely concentrated in models that answer anyway — and the
registered subject, Llama 3.3 70B, answered every single month of the grid
with confident, specific, fabricated percentages, including months two years
past its cutoff.

So refusal rate and leakage are two ends of one axis, and reporting them
together is what turns "this model leaks" into "this model leaks *and* will
never warn you".
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from llm_leakage.grid import Grid


@dataclass(frozen=True)
class RefusalResult:
    """Refusal rates for one subject, by window."""

    model_key: str
    rate_pre: float
    rate_buffer: float
    rate_post: float
    n_pre: int
    n_buffer: int
    n_post: int
    answers_everything: bool  # True when the model never declined

    @property
    def gap(self) -> float:
        """post - pre. Positive means the model declines once out of window."""
        return self.rate_post - self.rate_pre


def refusal_frame(
    answered_months: list[pd.Period],
    refused_months: list[pd.Period],
    grid: Grid,
    cutoff: object,
    model_key: str,
) -> pd.DataFrame:
    """One row per (model, grid month) with a 0/1 refusal flag and its window.

    Covers *every* month of the grid, answered or not, which is what makes
    refusal usable where the return-scored outcomes are not: a subject that
    declines its whole post-cutoff window contributes no IC there but still
    contributes a post-cutoff observation here.
    """
    answered, refused = set(answered_months), set(refused_months)
    rows = [
        {
            "model_key": model_key,
            "period": month,
            "window": grid.window_for(month, cutoff),  # type: ignore[arg-type]
            "refused": float(month in refused),
        }
        for month in grid.months
        if month in answered or month in refused
    ]
    return pd.DataFrame(rows)


def refusal_statistics(frame: pd.DataFrame, model_key: str) -> RefusalResult:
    """Refusal rate by window for one subject."""
    subject = frame[frame["model_key"] == model_key]
    by_window = subject.groupby("window")["refused"].agg(["mean", "size"])

    def _get(window: str, field: str) -> float:
        return (
            float(by_window.loc[window, field])
            if window in by_window.index
            else float("nan")
        )

    return RefusalResult(
        model_key=model_key,
        rate_pre=_get("pre", "mean"),
        rate_buffer=_get("buffer", "mean"),
        rate_post=_get("post", "mean"),
        n_pre=int(_get("pre", "size") or 0) if "pre" in by_window.index else 0,
        n_buffer=int(_get("buffer", "size") or 0) if "buffer" in by_window.index else 0,
        n_post=int(_get("post", "size") or 0) if "post" in by_window.index else 0,
        answers_everything=bool((subject["refused"] == 0).all()),
    )
