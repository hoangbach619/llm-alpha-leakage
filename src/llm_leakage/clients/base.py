"""Abstract LLM client and the structured signal it must return.

Every client returns the same shape — a per-ticker directional score — so the
experiment layer is model-agnostic. Concrete clients differ only in *how* they
produce and cache the response.
"""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class SignalResponse:
    """A cross-sectional directional view over a universe at one date.

    `scores` maps ticker -> a real-valued conviction score where larger means
    more bullish over the forward horizon. Only the cross-sectional *ranking*
    is used downstream, so the scale is free; sign and order carry the meaning.
    """

    scores: dict[str, float]
    raw: str  # verbatim model output, retained for auditability


class LLMClient(ABC):
    """Interface for any model that can emit a cross-sectional signal."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Identifier mixed into the cache key; pins responses to a model."""

    @abstractmethod
    def generate_signal(self, prompt: str) -> SignalResponse:
        """Return a structured directional signal for the given prompt."""

    def cache_key(self, prompt: str) -> str:
        """Deterministic key for (model, prompt).

        Hashing the model name alongside the prompt means switching models never
        returns a stale response, and an unchanged (model, prompt) pair is never
        re-billed. SHA-256 over the JSON-encoded pair avoids collisions and
        filesystem-unsafe characters.
        """
        payload = json.dumps(
            {"model": self.model_name, "prompt": prompt},
            sort_keys=True,
            ensure_ascii=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()
