"""Unit tests for config loading and pre-registration validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from llm_leakage.config import load_config

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONFIG = _REPO_ROOT / "configs" / "gpt4o.yaml"
_GEMINI_CONFIG = _REPO_ROOT / "configs" / "gemini.yaml"
_GROQ_CONFIG = _REPO_ROOT / "configs" / "groq.yaml"


def test_shipped_config_loads_and_validates() -> None:
    cfg = load_config(_CONFIG)
    assert cfg.model_name == "gpt-4o-2024-08-06"
    assert len(cfg.universe) == 50
    assert cfg.seed == 42


def test_gemini_config_loads_and_validates() -> None:
    cfg = load_config(_GEMINI_CONFIG)
    assert cfg.model_name == "gemini-2.5-flash"
    assert len(cfg.universe) == 50
    # Monthly cadence on both sides; post is shorter because the cutoff-to-now
    # window is only ~1 year (see the single-regime limitation in the config).
    assert len(cfg.pre_cutoff_dates) == 24
    assert len(cfg.post_cutoff_dates) == 12
    assert max(cfg.pre_cutoff_dates) < min(cfg.post_cutoff_dates)


def test_groq_config_loads_and_validates() -> None:
    cfg = load_config(_GROQ_CONFIG)
    assert cfg.model_name == "llama-3.3-70b-versatile"
    assert cfg.training_cutoff.isoformat() == "2023-12-31"
    assert len(cfg.universe) == 50
    # Monthly cadence; the Dec-2023 cutoff leaves a long (~2yr) post window.
    assert len(cfg.pre_cutoff_dates) == 24
    assert len(cfg.post_cutoff_dates) == 25
    assert max(cfg.pre_cutoff_dates) < min(cfg.post_cutoff_dates)


def test_all_subjects_share_universe_horizon_seed() -> None:
    # The cross-model comparison only makes sense if everything but the model and
    # its cutoff-dependent dates is held fixed across all three subjects.
    gpt = load_config(_CONFIG)
    gem = load_config(_GEMINI_CONFIG)
    groq = load_config(_GROQ_CONFIG)
    assert gem.universe == gpt.universe == groq.universe
    assert (
        gem.forward_horizon_days
        == gpt.forward_horizon_days
        == groq.forward_horizon_days
    )
    assert gem.seed == gpt.seed == groq.seed
    assert len({gpt.training_cutoff, gem.training_cutoff, groq.training_cutoff}) == 3


def test_gemini_and_gpt4o_share_universe_horizon_seed() -> None:
    # The cross-model comparison only makes sense if everything but the model and
    # its cutoff-dependent dates is held fixed.
    gpt = load_config(_CONFIG)
    gem = load_config(_GEMINI_CONFIG)
    assert gem.universe == gpt.universe
    assert gem.forward_horizon_days == gpt.forward_horizon_days
    assert gem.seed == gpt.seed
    assert gem.training_cutoff != gpt.training_cutoff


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
