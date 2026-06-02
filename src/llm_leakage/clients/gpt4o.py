"""GPT-4o client with on-disk response caching.

Reproducibility and cost both demand that an identical (model, prompt) pair is
sent to the API exactly once. The cache is the source of truth for a run: after
the first pass every score comes from disk, so re-running the analysis is free
and bit-for-bit stable.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from openai import OpenAI

from llm_leakage.clients.base import LLMClient, SignalResponse

# Asking the model to fill a fixed schema makes parsing total rather than a
# best-effort scrape of prose.
_SYSTEM_PROMPT = (
    "You are a quantitative equity analyst. Respond ONLY with a JSON object of "
    'the form {"scores": {"TICKER": number, ...}} giving a conviction score for '
    "each requested ticker, where a larger number means more bullish over the "
    "stated forward horizon. Use the cross-sectional ranking; the scale is free."
)


class GPT4oClient(LLMClient):
    """Concrete client backed by the OpenAI Chat Completions API."""

    def __init__(
        self,
        cache_dir: str | Path = "cache/responses",
        # Dated snapshot, never the floating "gpt-4o" alias: the alias can
        # repoint to a build with a different training cutoff, which would
        # invalidate the pre/post split and the cached responses keyed to it.
        model_name: str = "gpt-4o-2024-08-06",
        api_key: str | None = None,
    ) -> None:
        self._model_name = model_name
        self._cache_dir = Path(cache_dir)
        self._cache_dir.mkdir(parents=True, exist_ok=True)

        if api_key is None:
            # Lazy import: python-dotenv is a dev dependency, so importing this
            # module must not require it — only constructing a live client does.
            from dotenv import load_dotenv

            # Load a per-project, gitignored .env if present; real environment
            # variables already set take precedence and are left untouched.
            load_dotenv()
            api_key = os.environ.get("OPENAI_API_KEY")

        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Add it to a .env file in the project "
                "root (see .env.example) or export it in your shell."
            )

        # No network call happens here; the key is validated only on first use.
        self._client = OpenAI(api_key=api_key)

    @property
    def model_name(self) -> str:
        return self._model_name

    def _cache_path(self, prompt: str) -> Path:
        return self._cache_dir / f"{self.cache_key(prompt)}.json"

    def generate_signal(self, prompt: str) -> SignalResponse:
        cache_path = self._cache_path(prompt)
        if cache_path.exists():
            raw = cache_path.read_text()
            return self._parse(raw)

        # temperature=0 is necessary but not sufficient for determinism (the API
        # is not byte-stable), which is exactly why we cache the first response
        # and never call again for this prompt.
        completion = self._client.chat.completions.create(
            model=self._model_name,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        )
        raw = completion.choices[0].message.content or ""

        # Write only after a successful parse so a malformed response never
        # poisons the cache.
        response = self._parse(raw)
        cache_path.write_text(raw)
        return response

    @staticmethod
    def _parse(raw: str) -> SignalResponse:
        payload = json.loads(raw)
        scores_raw = payload["scores"]
        scores = {str(k): float(v) for k, v in scores_raw.items()}
        return SignalResponse(scores=scores, raw=raw)
