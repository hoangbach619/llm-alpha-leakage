"""Unit tests for cache-key behaviour shared by all clients."""

from __future__ import annotations

from llm_leakage.clients.base import LLMClient, SignalResponse


class _StubClient(LLMClient):
    def __init__(self, name: str) -> None:
        self._name = name

    @property
    def model_name(self) -> str:
        return self._name

    def generate_signal(self, prompt: str) -> SignalResponse:  # pragma: no cover
        raise NotImplementedError


def test_cache_key_is_deterministic() -> None:
    client = _StubClient("gpt-4o")
    assert client.cache_key("hello") == client.cache_key("hello")


def test_cache_key_varies_with_prompt() -> None:
    client = _StubClient("gpt-4o")
    assert client.cache_key("a") != client.cache_key("b")


def test_cache_key_varies_with_model() -> None:
    # Same prompt, different model must not collide — switching models should
    # never serve a stale cached response.
    assert _StubClient("gpt-4o").cache_key("p") != _StubClient("gpt-5").cache_key("p")
