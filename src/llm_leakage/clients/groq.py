"""Groq client: a third model-agnostic subject (hosted open-weight Llama).

Shares the cache-key discipline of the base class — the key hashes (model,
prompt), so Groq, Gemini and GPT-4o responses live side by side in one cache
directory without colliding — and returns the identical ``SignalResponse``
shape, so nothing downstream changes. Groq exposes an OpenAI-compatible Chat
Completions API, so the call mirrors the GPT-4o client almost exactly.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from groq import APIStatusError, Groq

from llm_leakage.clients.base import LLMClient, SignalResponse

# Same fixed-schema instruction as the other clients so all three models receive
# an identical task and parsing is total rather than a scrape of prose.
_SYSTEM_PROMPT = (
    "You are a quantitative equity analyst. Respond ONLY with a JSON object of "
    'the form {"scores": {"TICKER": number, ...}} giving a conviction score for '
    "each requested ticker, where a larger number means more bullish over the "
    "stated forward horizon. Use the cross-sectional ranking; the scale is free."
)

# The free tier is rate-limited per minute (RPM and TPM); a burst of dates would
# otherwise crash the run with HTTP 429. Groq's endpoint can also return transient
# 5xx under load. We retry both with exponential backoff. Backoff timing is
# intentionally non-random: once a call succeeds its response is cached, so retry
# delays never affect the reproducible output.
_MAX_RETRIES = 5
_BASE_DELAY_SECONDS = 2.0


def _is_transient(status_code: int | None) -> bool:
    """True for HTTP statuses worth retrying: rate limiting and server 5xx."""
    if status_code is None:
        return False
    return status_code == 429 or 500 <= status_code < 600


class GroqClient(LLMClient):
    """Concrete client backed by Groq's OpenAI-compatible Chat Completions API."""

    def __init__(
        self,
        cache_dir: str | Path = "cache/responses",
        # Pinned hosted model id, never a floating alias (e.g. "llama-3.3-70b" or
        # a "-latest" tag): an alias can repoint to a build with a different
        # training cutoff and break the pre/post split. This versioned id is the
        # one Groq serves and rate-limits by name.
        model_name: str = "llama-3.3-70b-versatile",
        api_key: str | None = None,
    ) -> None:
        self._model_name = model_name
        self._cache_dir = Path(cache_dir)
        self._cache_dir.mkdir(parents=True, exist_ok=True)

        if api_key is None:
            # Read only from the environment — never load a .env here. Entry
            # points (the notebook, a script runner) own dotenv loading, which
            # keeps python-dotenv a dev-only dependency and lets the missing-key
            # path be exercised in tests by clearing the variable.
            api_key = os.environ.get("GROQ_API_KEY")

        if not api_key:
            raise RuntimeError(
                "GROQ_API_KEY is not set. Load it from a .env at your entry "
                "point (see .env.example) or export it in your shell."
            )

        # No network call happens here; the key is validated only on first use.
        self._client = Groq(api_key=api_key)

    @property
    def model_name(self) -> str:
        return self._model_name

    def _cache_path(self, prompt: str) -> Path:
        return self._cache_dir / f"{self.cache_key(prompt)}.json"

    def generate_signal(self, prompt: str) -> SignalResponse:
        cache_path = self._cache_path(prompt)
        if cache_path.exists():
            return self._parse(cache_path.read_text())

        raw = self._call_with_backoff(prompt)

        # Write only after a successful parse so a malformed response never
        # poisons the cache.
        response = self._parse(raw)
        cache_path.write_text(raw)
        return response

    def _call_with_backoff(self, prompt: str) -> str:
        # temperature=0 and JSON object mode mirror the GPT-4o and Gemini clients;
        # the system instruction carries the fixed schema.
        for attempt in range(_MAX_RETRIES):
            try:
                completion = self._client.chat.completions.create(
                    model=self._model_name,
                    temperature=0,
                    response_format={"type": "json_object"},
                    messages=[
                        {"role": "system", "content": _SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                )
                return completion.choices[0].message.content or ""
            except APIStatusError as exc:
                # Retry transient failures (429 rate limit, 5xx overload); any
                # other status is a real error and propagates immediately.
                is_last = attempt == _MAX_RETRIES - 1
                if not _is_transient(exc.status_code) or is_last:
                    raise
                time.sleep(_BASE_DELAY_SECONDS * (2**attempt))
        # Unreachable: the loop either returns or raises on the final attempt.
        raise RuntimeError("retry loop exited without a response")

    @staticmethod
    def _parse(raw: str) -> SignalResponse:
        payload = json.loads(raw)
        scores_raw = payload["scores"]
        scores = {str(k): float(v) for k, v in scores_raw.items()}
        return SignalResponse(scores=scores, raw=raw)
