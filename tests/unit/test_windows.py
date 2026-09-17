"""Unit tests for per-model window derivation and price-span computation."""

from __future__ import annotations

from datetime import date, timedelta
from itertools import pairwise
from pathlib import Path

import pytest

from llm_leakage.config import load_config
from llm_leakage.v1.windows import derive_windows, price_spans

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def test_reproduces_registered_llama_windows() -> None:
    # The derivation must reproduce the registered Llama 3.3 70B windows
    # exactly — the strongest available regression: the rules and the locked
    # config were written independently.
    cfg = load_config(_REPO_ROOT / "configs" / "groq.yaml")
    pre, post = derive_windows(
        cfg.training_cutoff,
        buffer_days=cfg.buffer_days,
        pre_months=24,
        post_end=date(2026, 4, 15),
    )
    assert pre == cfg.pre_cutoff_dates
    assert post == cfg.post_cutoff_dates


def test_windows_respect_buffer_strictly() -> None:
    cutoff = date(2023, 10, 1)
    buffer_days = 90
    pre, post = derive_windows(
        cutoff, buffer_days=buffer_days, pre_months=24, post_end=date(2026, 4, 15)
    )
    buffer_start = cutoff - timedelta(days=buffer_days)
    buffer_end = cutoff + timedelta(days=buffer_days)
    assert all(d < buffer_start for d in pre)
    assert all(d > buffer_end for d in post)
    assert len(pre) == 24
    assert all(d.day == 15 for d in pre + post)


def test_windows_are_monthly_and_ordered() -> None:
    pre, post = derive_windows(
        date(2024, 6, 30), buffer_days=90, pre_months=12, post_end=date(2026, 4, 15)
    )
    for series in (pre, post):
        assert list(series) == sorted(series)
        months = [d.year * 12 + d.month for d in series]
        assert all(b - a == 1 for a, b in pairwise(months))


def test_post_end_is_inclusive_bound() -> None:
    _, post = derive_windows(
        date(2023, 12, 31), buffer_days=90, pre_months=24, post_end=date(2026, 4, 15)
    )
    assert post[-1] == date(2026, 4, 15)
    assert all(d <= date(2026, 4, 15) for d in post)


def test_cutoff_too_late_for_post_window_raises() -> None:
    # A cutoff so late that no post date fits before post_end must fail loudly
    # rather than register an unrunnable experiment.
    with pytest.raises(ValueError, match="no post-cutoff dates"):
        derive_windows(
            date(2026, 3, 31), buffer_days=90, pre_months=24, post_end=date(2026, 4, 15)
        )


def test_price_spans_reproduce_llama_parquet_keys() -> None:
    # The spans must recompute the exact keys of the snapshotted parquets so a
    # regeneration stays offline: IC test 2021-10-05..2026-05-16, recall test
    # 2021-08-31..2026-05-16.
    cfg = load_config(_REPO_ROOT / "configs" / "groq.yaml")
    (t1_start, t1_end), (t2_start, t2_end) = price_spans(cfg)
    assert (t1_start, t1_end) == (date(2021, 10, 5), date(2026, 5, 16))
    assert (t2_start, t2_end) == (date(2021, 8, 31), date(2026, 5, 16))
