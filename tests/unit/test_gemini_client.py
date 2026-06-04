"""Unit tests for GeminiClient construction (no network)."""

from __future__ import annotations

from pathlib import Path

import pytest

from llm_leakage.clients import GeminiClient


def test_missing_api_key_raises_clear_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Empty dir + no env var so neither the shell nor a .env can supply a key.
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GOOGLE_API_KEY"):
        GeminiClient(cache_dir=tmp_path / "cache")


def test_explicit_api_key_is_accepted(tmp_path: Path) -> None:
    # An explicit key bypasses the environment entirely; no network call here.
    client = GeminiClient(api_key="test-key", cache_dir=tmp_path / "cache")
    assert client.model_name == "gemini-2.5-flash"


def test_cache_key_does_not_collide_with_gpt4o(tmp_path: Path) -> None:
    # Same prompt, different model => different cache file, so the two subjects'
    # responses never overwrite each other in a shared cache directory.
    from llm_leakage.clients import GPT4oClient

    gem = GeminiClient(api_key="k", cache_dir=tmp_path)
    gpt = GPT4oClient(api_key="k", cache_dir=tmp_path)
    assert gem.cache_key("same prompt") != gpt.cache_key("same prompt")
