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

# The default task instruction: emit a cross-sectional conviction ranking. Test 1
# (the IC leakage test) uses this. A second task — the direct recall probe (test
# 2) — supplies its own system prompt, which is why the cache key folds in a
# non-default system prompt (see ``cache_key``).
DEFAULT_SYSTEM_PROMPT = (
    "You are a quantitative equity analyst. Respond ONLY with a JSON object of "
    'the form {"scores": {"TICKER": number, ...}} giving a conviction score for '
    "each requested ticker, where a larger number means more bullish over the "
    "stated forward horizon. Use the cross-sectional ranking; the scale is free."
)


class ModelRefusal(RuntimeError):
    """The model declined to answer rather than returning the requested schema.

    A refusal is data, not an error. Asked to recall a month it has no training
    coverage for, a model may say so outright instead of inventing numbers, and
    how often it does that is itself a label-free contamination signal — one
    that needs no prices and no scoring. Refusals are therefore cached like any
    other response and carried into the panel as a flag, not dropped.
    """


@dataclass(frozen=True)
class SignalResponse:
    """A structured per-ticker numeric view, parsed from the model's JSON.

    `scores` maps ticker -> a real-valued number. Its meaning depends on the
    task: for the IC test it is a conviction score (only the cross-sectional
    *ranking* matters, so the scale is free); for the recall probe it is the
    model's recalled monthly return in percent.
    """

    scores: dict[str, float]
    raw: str  # verbatim model output, retained for auditability


class LLMClient(ABC):
    """Interface for any model that can emit a structured per-ticker response."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Identifier mixed into the cache key; pins responses to a model."""

    @property
    def system_prompt(self) -> str:
        """Task instruction sent as the system message.

        Defaults to the ranking task. Concrete clients may accept a different one
        (e.g. the recall probe), and ``cache_key`` mixes it in when it is
        non-default so two tasks on the same model never share a cache entry.
        """
        return DEFAULT_SYSTEM_PROMPT

    @abstractmethod
    def generate_signal(self, prompt: str) -> SignalResponse:
        """Return a structured per-ticker response for the given prompt."""

    def cache_key(self, prompt: str) -> str:
        """Deterministic key for (model, prompt[, non-default system prompt]).

        Hashing the model name alongside the prompt means switching models never
        returns a stale response, and an unchanged pair is never re-billed. The
        system prompt is included only when it differs from the default, so the
        recall task gets its own cache entries while the ranking task keeps its
        original (model, prompt) keys. SHA-256 over the JSON payload avoids
        collisions and filesystem-unsafe characters.
        """
        payload: dict[str, str] = {"model": self.model_name, "prompt": prompt}
        if self.system_prompt != DEFAULT_SYSTEM_PROMPT:
            payload["system"] = self.system_prompt
        encoded = json.dumps(payload, sort_keys=True, ensure_ascii=True)
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()
