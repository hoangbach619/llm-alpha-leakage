"""Gemini client with the same on-disk cache and structured-output contract.

A second model-agnostic subject for the leakage benchmark. It shares the
cache-key discipline of the base class — the key hashes (model, prompt), so
Gemini and GPT-4o responses live side by side in the same cache directory
without colliding — and returns the identical ``SignalResponse`` shape, so
nothing downstream changes.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from google import genai
from google.genai import errors, types

from llm_leakage.clients.base import LLMClient, SignalResponse

# Same fixed-schema instruction as the GPT-4o client so the two models receive
# an identical task and parsing is total rather than a scrape of prose.
_SYSTEM_PROMPT = (
    "You are a quantitative equity analyst. Respond ONLY with a JSON object of "
    'the form {"scores": {"TICKER": number, ...}} giving a conviction score for '
    "each requested ticker, where a larger number means more bullish over the "
    "stated forward horizon. Use the cross-sectional ranking; the scale is free."
)

# Free-tier accounts are rate-limited per minute; a burst of dates would
# otherwise crash the run with HTTP 429. The model endpoint also returns
# transient 5xx (notably 503 "high demand" overloads) under load, which a full
# run hits more often. We retry both with exponential backoff. Backoff timing is
# intentionally non-random: once a call succeeds its response is cached, so retry
# delays never affect the reproducible output.
_MAX_RETRIES = 5
_BASE_DELAY_SECONDS = 2.0


def _is_transient(status_code: int | None) -> bool:
    """True for HTTP statuses worth retrying: rate limiting and server 5xx."""
    if status_code is None:
        return False
    return status_code == 429 or 500 <= status_code < 600


class GeminiClient(LLMClient):
    """Concrete client backed by Google's Gen AI SDK (google-genai)."""

    def __init__(
        self,
        cache_dir: str | Path = "cache/responses",
        # Stable GA model id, never a floating alias (e.g. "gemini-2.5-flash-latest"
        # or "gemini-flash"): an alias can repoint to a build with a different
        # training cutoff and break the pre/post split. Gemini's GA stable ids
        # carry no date suffix — unlike the OpenAI snapshot — but this id is
        # version-locked by Google and does not change underneath us. Flash (not
        # Pro) is the default: 2.5 Pro has zero free-tier quota (a live free-key
        # call returns 429 RESOURCE_EXHAUSTED with limit:0), while 2.5 Flash is
        # free-tier eligible. Both share the January 2025 knowledge cutoff.
        model_name: str = "gemini-2.5-flash",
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
            api_key = os.environ.get("GOOGLE_API_KEY")

        if not api_key:
            raise RuntimeError(
                "GOOGLE_API_KEY is not set. Load it from a .env at your entry "
                "point (see .env.example) or export it in your shell."
            )

        self._client = genai.Client(api_key=api_key)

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
        # The system instruction is carried via config; temperature 0 and JSON
        # mime type mirror the GPT-4o client.
        config = types.GenerateContentConfig(
            temperature=0,
            response_mime_type="application/json",
            system_instruction=_SYSTEM_PROMPT,
        )
        for attempt in range(_MAX_RETRIES):
            try:
                response = self._client.models.generate_content(
                    model=self._model_name,
                    contents=prompt,
                    config=config,
                )
                return response.text or ""
            except errors.APIError as exc:
                # Retry transient failures (429 rate limit, 5xx overload); any
                # other status is a real error and propagates immediately.
                is_last = attempt == _MAX_RETRIES - 1
                if not _is_transient(exc.code) or is_last:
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
