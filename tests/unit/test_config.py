"""Unit tests for config loading and pre-registration validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from llm_leakage.config import load_config

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONFIG = _REPO_ROOT / "configs" / "gpt4o.yaml"


def test_shipped_config_loads_and_validates() -> None:
    cfg = load_config(_CONFIG)
    assert cfg.model_name == "gpt-4o-2024-08-06"
    assert len(cfg.universe) == 25
    assert cfg.seed == 42


def test_buffer_window_brackets_cutoff() -> None:
    cfg = load_config(_CONFIG)
    assert cfg.buffer_start < cfg.training_cutoff < cfg.buffer_end


def test_pre_dates_precede_post_dates() -> None:
    cfg = load_config(_CONFIG)
    assert max(cfg.pre_cutoff_dates) < min(cfg.post_cutoff_dates)


def test_validation_rejects_overlapping_pre_date(tmp_path: Path) -> None:
    # A pre-cutoff date sitting inside the buffer is an invalid pre-registration.
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        "model_name: gpt-4o\n"
        "training_cutoff: '2023-10-01'\n"
        "buffer_days: 90\n"
        "universe: [AAPL, MSFT, AMZN, GOOGL, META]\n"
        "forward_horizon_days: 21\n"
        "pre_cutoff_dates: ['2023-09-01']\n"  # inside the 90-day buffer
        "post_cutoff_dates: ['2024-01-15']\n"
        "seed: 42\n"
    )
    with pytest.raises(ValueError):
        load_config(bad)
