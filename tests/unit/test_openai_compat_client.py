"""Unit tests for the provider-agnostic OpenAI-compatible client (no network)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from llm_leakage.clients import GroqClient, OpenAICompatClient
from llm_leakage.experiment.recall_test import RECALL_SYSTEM_PROMPT

_BASE_URL = "https://api.together.xyz/v1"


def _client(tmp_path: Path, **kwargs: object) -> OpenAICompatClient:
    defaults: dict[str, object] = {
        "cache_dir": tmp_path / "cache",
        "model_name": "Qwen/Qwen2.5-72B-Instruct-Turbo",
        "base_url": _BASE_URL,
        "api_key": "test-key",
    }
    defaults.update(kwargs)
    return OpenAICompatClient(**defaults)  # type: ignore[arg-type]


def test_missing_api_key_names_exact_env_var(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The error must tell the user exactly what to export.
    monkeypatch.delenv("TOGETHER_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="TOGETHER_API_KEY"):
        _client(tmp_path, api_key=None)

    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        _client(tmp_path, api_key=None, api_key_env="OPENROUTER_API_KEY")


def test_env_var_key_is_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TOGETHER_API_KEY", "from-env")
    client = _client(tmp_path, api_key=None)
    assert client.model_name == "Qwen/Qwen2.5-72B-Instruct-Turbo"


def test_cache_key_matches_groq_client_for_same_subject(tmp_path: Path) -> None:
    # The key hashes (model, prompt[, system]) and never the provider or client
    # class, so the registered Llama cache is readable through this client.
    compat = _client(tmp_path, model_name="llama-3.3-70b-versatile")
    groq = GroqClient(api_key="k", cache_dir=tmp_path)
    assert compat.cache_key("same prompt") == groq.cache_key("same prompt")

    compat_recall = _client(
        tmp_path,
        model_name="llama-3.3-70b-versatile",
        system_prompt=RECALL_SYSTEM_PROMPT,
    )
    groq_recall = GroqClient(
        api_key="k", cache_dir=tmp_path, system_prompt=RECALL_SYSTEM_PROMPT
    )
    assert compat_recall.cache_key("p") == groq_recall.cache_key("p")
    # ...and the two tasks never share an entry.
    assert compat_recall.cache_key("p") != compat.cache_key("p")


def test_cache_hit_needs_no_network_and_is_not_logged(tmp_path: Path) -> None:
    # A cached response is served from disk before any HTTP call, and the JSONL
    # audit log records only fresh (billed) calls — cache hits leave no entry.
    log_path = tmp_path / "raw.jsonl"
    client = _client(tmp_path, jsonl_log=log_path)
    prompt = "rank these"
    cached = json.dumps({"scores": {"AAPL": 1.5, "MSFT": -0.5}})
    cache_file = tmp_path / "cache" / f"{client.cache_key(prompt)}.json"
    cache_file.write_text(cached)

    response = client.generate_signal(prompt)
    assert response.scores == {"AAPL": 1.5, "MSFT": -0.5}
    assert response.raw == cached
    assert not log_path.exists()


def test_malformed_cached_payload_raises(tmp_path: Path) -> None:
    client = _client(tmp_path)
    prompt = "rank these"
    cache_file = tmp_path / "cache" / f"{client.cache_key(prompt)}.json"
    cache_file.write_text(json.dumps({"not_scores": {}}))
    with pytest.raises(KeyError):
        client.generate_signal(prompt)
