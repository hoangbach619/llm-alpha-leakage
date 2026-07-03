"""Derive per-model evaluation windows from a documented training cutoff.

CRITICAL METHODOLOGY POINT: each subject's pre- and post-cutoff windows are
derived from *that model's* documented cutoff, never reused from another
subject. The derivation below is the one that produced the registered Llama
3.3 70B windows in configs/groq.yaml (cutoff 2023-12-31, 90-day buffer,
24 monthly pre dates 2021-10-15..2023-09-15, 25 monthly post dates
2024-04-15..2026-04-15), which the unit tests pin as a regression.

The rules, identical for every subject:

* Dates fall on the 15th of the month, monthly. The ~30-day spacing exceeds
  the 21-day forward horizon, so adjacent forward windows never overlap.
* A ``buffer_days`` window on each side of the cutoff is ambiguous and
  excluded; prediction dates fall strictly outside it.
* The pre window is the latest ``pre_months`` monthly dates strictly before
  the buffer start (equal pre-window length across subjects).
* The post window is every monthly date strictly after the buffer end, up to
  and including ``post_end`` — the last date whose forward return is realised
  in the frozen price snapshot, held identical across subjects so every model
  is scored against the same realised-price history.
"""

from __future__ import annotations

from datetime import date, timedelta

from llm_leakage.config import Config

# Price-panel margins used by every registered run. Test 1 loads daily prices
# from shortly before the first prediction date through the last forward
# return; test 2 needs the prior month-end close for the first recalled month,
# so it starts ~45 days earlier. These constants reproduce the exact parquet
# cache keys of the registered Llama run, so a re-run stays offline.
_TEST1_START_MARGIN_DAYS = 10
_TEST2_START_MARGIN_DAYS = 45
_END_MARGIN_DAYS = 10


def _month_shift(year: int, month: int, delta: int) -> tuple[int, int]:
    """(year, month) shifted by delta calendar months."""
    idx = year * 12 + (month - 1) + delta
    return idx // 12, idx % 12 + 1


def derive_windows(
    training_cutoff: date,
    *,
    buffer_days: int = 90,
    pre_months: int = 24,
    post_end: date,
    day_of_month: int = 15,
) -> tuple[tuple[date, ...], tuple[date, ...]]:
    """Pre- and post-cutoff prediction dates for one model's documented cutoff.

    Returns ``(pre_dates, post_dates)``, both chronologically ascending.
    Raises ``ValueError`` if either window would be empty — a cutoff too close
    to ``post_end`` cannot support a post window and must not be silently run.
    """
    if pre_months <= 0:
        raise ValueError("pre_months must be positive")
    buffer_start = training_cutoff - timedelta(days=buffer_days)
    buffer_end = training_cutoff + timedelta(days=buffer_days)

    # Pre: walk back month by month from the buffer-start month until the
    # candidate 15th is strictly before the buffer, then take pre_months dates.
    year, month = buffer_start.year, buffer_start.month
    while date(year, month, day_of_month) >= buffer_start:
        year, month = _month_shift(year, month, -1)
    pre: list[date] = []
    for _ in range(pre_months):
        pre.append(date(year, month, day_of_month))
        year, month = _month_shift(year, month, -1)
    pre.reverse()

    # Post: walk forward from the buffer-end month until strictly past the
    # buffer, then collect through post_end.
    year, month = buffer_end.year, buffer_end.month
    while date(year, month, day_of_month) <= buffer_end:
        year, month = _month_shift(year, month, 1)
    post: list[date] = []
    while date(year, month, day_of_month) <= post_end:
        post.append(date(year, month, day_of_month))
        year, month = _month_shift(year, month, 1)

    if not post:
        raise ValueError(
            f"cutoff {training_cutoff} with a {buffer_days}-day buffer leaves "
            f"no post-cutoff dates on or before {post_end}"
        )
    return tuple(pre), tuple(post)


def price_spans(cfg: Config) -> tuple[tuple[date, date], tuple[date, date]]:
    """Price-panel date spans for test 1 and test 2 of a registered config.

    Returns ``((t1_start, t1_end), (t2_start, t2_end))``. Derived, not chosen:
    the spans are a pure function of the config's dates and horizon, so a
    re-run recomputes the identical parquet cache key and stays offline.
    """
    first = min(cfg.all_dates)
    last = max(cfg.all_dates)
    end = last + timedelta(days=cfg.forward_horizon_days + _END_MARGIN_DAYS)
    t1_start = first - timedelta(days=_TEST1_START_MARGIN_DAYS)
    t2_start = first - timedelta(days=_TEST2_START_MARGIN_DAYS)
    return (t1_start, end), (t2_start, end)
