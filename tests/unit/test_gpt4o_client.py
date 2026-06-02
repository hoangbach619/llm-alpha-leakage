"""Unit tests for GPT4oClient construction (no network)."""

from __future__ import annotations

from pathlib import Path

import pytest

from llm_leakage.clients import GPT4oClient


def test_missing_api_key_raises_clear_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Run from an empty dir with no env var so neither the shell nor a .env can
    # supply a key; construction must fail loudly rather than later mid-run.
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        GPT4oClient(cache_dir=tmp_path / "cache")


def test_explicit_api_key_is_accepted(tmp_path: Path) -> None:
    # An explicit key bypasses the environment entirely; no network call here.
    client = GPT4oClient(api_key="sk-test", cache_dir=tmp_path / "cache")
    assert client.model_name == "gpt-4o-2024-08-06"
