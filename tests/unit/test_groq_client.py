"""Unit tests for GroqClient construction (no network)."""

from __future__ import annotations

from pathlib import Path

import pytest

from llm_leakage.clients import GeminiClient, GroqClient


def test_missing_api_key_raises_clear_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The client reads only os.environ and never loads a .env, so clearing the
    # variable is enough to exercise the missing-key path.
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        GroqClient(cache_dir=tmp_path / "cache")


def test_explicit_api_key_is_accepted(tmp_path: Path) -> None:
    # An explicit key bypasses the environment entirely; no network call here.
    client = GroqClient(api_key="test-key", cache_dir=tmp_path / "cache")
    assert client.model_name == "llama-3.3-70b-versatile"


def test_cache_key_does_not_collide_with_gemini(tmp_path: Path) -> None:
    # Same prompt, different model => different cache file, so the subjects'
    # responses never overwrite each other in a shared cache directory.
    groq = GroqClient(api_key="k", cache_dir=tmp_path)
    gem = GeminiClient(api_key="k", cache_dir=tmp_path)
    assert groq.cache_key("same prompt") != gem.cache_key("same prompt")
