"""A client that answers only from the response cache, never from the network.

Every published number must regenerate from the artefacts in the repository
without an API key and without re-billing a single call. That is easy to claim
and easy to break: a live client falls back to the network on a cache miss, so a
"reproduction" can quietly become a fresh, differently-seeded run.

``OfflineClient`` removes the fallback. It wraps any concrete client purely to
borrow its identity — the model name and system prompt that define the cache key
— and raises :class:`CacheMiss` rather than calling out. Analysis scripts use it
by default; only the runners that are explicitly allowed to spend take a live
client.
"""

from __future__ import annotations

import json
from pathlib import Path

from llm_leakage.clients.base import (
    DEFAULT_SYSTEM_PROMPT,
    LLMClient,
    ModelRefusal,
    SignalResponse,
)


class CacheMiss(LookupError):
    """Raised when an offline run needs a response that was never cached."""


class OfflineClient(LLMClient):
    """Replays cached responses for one (model, system prompt) pair."""

    def __init__(
        self,
        model_name: str,
        cache_dir: str | Path,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> None:
        self._model_name = model_name
        self._system_prompt = system_prompt
        self._cache_dir = Path(cache_dir)

    @property
    def model_name(self) -> str:
        """The hosted model id this replayer keys its cache entries under."""
        return self._model_name

    @property
    def system_prompt(self) -> str:
        """The task instruction; folded into the cache key when non-default."""
        return self._system_prompt

    def has(self, prompt: str) -> bool:
        """Whether this prompt's response is already on disk."""
        return (self._cache_dir / f"{self.cache_key(prompt)}.json").exists()

    def generate_signal(self, prompt: str) -> SignalResponse:
        """Replay the cached response, or raise rather than reach the network."""
        path = self._cache_dir / f"{self.cache_key(prompt)}.json"
        if not path.exists():
            raise CacheMiss(
                f"no cached response for model={self._model_name!r} at "
                f"{path.name}; run the live runner for this subject first"
            )
        raw = path.read_text()
        payload = json.loads(raw)
        if payload.get("refused"):
            raise ModelRefusal(payload.get("detail", "cached refusal"))
        scores = {str(k): float(v) for k, v in payload["scores"].items()}
        return SignalResponse(scores=scores, raw=raw)
