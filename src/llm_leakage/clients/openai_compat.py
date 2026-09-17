"""Provider-agnostic client for any OpenAI-compatible Chat Completions API.

One implementation serves Together AI, OpenRouter and Groq's OpenAI-compatible
endpoint: they differ only in ``base_url`` and which environment variable
holds the key. The cache-key discipline is inherited from the base class — the
key hashes (model, prompt[, non-default system prompt]) and never the serving
provider, so a subject's responses are portable across providers and the
registered Llama cache is readable by this client unchanged.

Beyond the shared disk cache, every *fresh* API response (a cache miss that
actually hit the network) is appended to a JSONL audit log with the prompt,
the verbatim response and the token usage, so a paid run leaves a complete,
append-only record and its cost can be projected from a smoke test.
"""

from __future__ import annotations

import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path

from openai import APIStatusError, BadRequestError, OpenAI

from llm_leakage.clients.base import (
    DEFAULT_SYSTEM_PROMPT,
    LLMClient,
    ModelRefusal,
    SignalResponse,
)

# Same retry discipline as the Groq client: rate limits and transient 5xx are
# retried with fixed exponential backoff (non-random — once a call succeeds its
# response is cached, so retry timing never affects the reproducible output).
_MAX_RETRIES = 5
_BASE_DELAY_SECONDS = 2.0


def _refusal_detail(exc: BadRequestError) -> str | None:
    """The model's own words when a 400 is a refusal rather than a bad request.

    Returns None for genuine client errors (a malformed request, an unknown
    model), which must keep propagating: silently recording those as refusals
    would turn a broken run into a fabricated finding.
    """
    try:
        body = exc.response.json()["error"]
    except Exception:  # pragma: no cover - non-JSON error body
        return None
    if body.get("code") != "json_validate_failed":
        return None
    return str(body.get("failed_generation", "")).strip() or "refused without detail"


def _is_transient(status_code: int | None) -> bool:
    """True for HTTP statuses worth retrying: rate limiting and server 5xx."""
    if status_code is None:
        return False
    return status_code == 429 or 500 <= status_code < 600


class OpenAICompatClient(LLMClient):
    """Client for any OpenAI-compatible endpoint, selected by ``base_url``."""

    def __init__(
        self,
        cache_dir: str | Path = "cache/responses",
        *,
        # Pinned hosted model id, never a floating alias: an alias can repoint
        # to a build with a different training cutoff and break the pre/post
        # split. The exact id comes from the model registry (configs/models.yaml).
        model_name: str,
        base_url: str,
        api_key_env: str = "TOGETHER_API_KEY",
        api_key: str | None = None,
        # Task instruction. Defaults to the ranking task (test 1); the recall
        # probe (test 2) passes its own, which the cache key folds in so the two
        # tasks never share a cache entry.
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        # Append-only audit log of fresh (non-cached) responses. None disables.
        jsonl_log: str | Path | None = None,
    ) -> None:
        self._model_name = model_name
        self._system_prompt = system_prompt
        self._base_url = base_url
        self._cache_dir = Path(cache_dir)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._jsonl_log = Path(jsonl_log) if jsonl_log is not None else None

        if api_key is None:
            # Read only from the environment — never load a .env here. Entry
            # points (a script runner, the notebook) own dotenv loading, which
            # keeps python-dotenv a dev-only dependency and lets the missing-key
            # path be exercised in tests by clearing the variable.
            api_key = os.environ.get(api_key_env)

        if not api_key:
            raise RuntimeError(
                f"{api_key_env} is not set. Export it in your shell "
                f"(export {api_key_env}=...) or add it to a .env loaded at "
                "your entry point (see .env.example)."
            )

        # No network call happens here; the key is validated only on first use.
        self._client = OpenAI(api_key=api_key, base_url=base_url)

    @property
    def model_name(self) -> str:
        """The exact hosted model id, pinned and mixed into every cache key."""
        return self._model_name

    @property
    def system_prompt(self) -> str:
        """The task instruction; folded into the cache key when non-default."""
        return self._system_prompt

    def _cache_path(self, prompt: str) -> Path:
        return self._cache_dir / f"{self.cache_key(prompt)}.json"

    def generate_signal(self, prompt: str) -> SignalResponse:
        """Return the cached response if present, else call the provider once."""
        cache_path = self._cache_path(prompt)
        if cache_path.exists():
            cached = cache_path.read_text()
            if json.loads(cached).get("refused"):
                raise ModelRefusal(json.loads(cached).get("detail", "cached refusal"))
            # Idempotent resume: an already-answered sample is never re-sent,
            # re-billed or re-logged, so an interrupted run just continues.
            return self._parse(cached)

        try:
            raw, usage = self._call_with_backoff(prompt)
        except BadRequestError as exc:
            # Providers that enforce JSON mode surface a refusal as a 400 with
            # the model's plain-text reply in `failed_generation`. Cache it so
            # the refusal is reproducible and never re-billed, then re-raise as
            # a refusal for the panel layer to record.
            detail = _refusal_detail(exc)
            if detail is None:
                raise
            cache_path.write_text(
                json.dumps({"scores": {}, "refused": True, "detail": detail}) + "\n"
            )
            raise ModelRefusal(detail) from None

        # Write only after a successful parse so a malformed response never
        # poisons the cache.
        response = self._parse(raw)
        self._log_response(prompt, raw, usage)
        cache_path.write_text(raw)
        return response

    def _call_with_backoff(self, prompt: str) -> tuple[str, dict[str, int]]:
        # temperature=0 and JSON object mode mirror the other clients; the
        # system instruction carries the fixed schema.
        for attempt in range(_MAX_RETRIES):
            try:
                completion = self._client.chat.completions.create(
                    model=self._model_name,
                    temperature=0,
                    response_format={"type": "json_object"},
                    messages=[
                        {"role": "system", "content": self._system_prompt},
                        {"role": "user", "content": prompt},
                    ],
                )
                usage = {
                    "prompt_tokens": (
                        completion.usage.prompt_tokens if completion.usage else 0
                    ),
                    "completion_tokens": (
                        completion.usage.completion_tokens if completion.usage else 0
                    ),
                }
                return completion.choices[0].message.content or "", usage
            except APIStatusError as exc:
                # Retry transient failures (429 rate limit, 5xx overload); any
                # other status is a real error and propagates immediately.
                is_last = attempt == _MAX_RETRIES - 1
                if not _is_transient(exc.status_code) or is_last:
                    raise
                time.sleep(_BASE_DELAY_SECONDS * (2**attempt))
        # Unreachable: the loop either returns or raises on the final attempt.
        raise RuntimeError("retry loop exited without a response")

    def _log_response(self, prompt: str, raw: str, usage: dict[str, int]) -> None:
        """Append one fresh response to the JSONL audit log, if enabled."""
        if self._jsonl_log is None:
            return
        self._jsonl_log.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "ts": datetime.now(UTC).isoformat(),
            "model": self._model_name,
            "base_url": self._base_url,
            "cache_key": self.cache_key(prompt),
            "system_prompt": self._system_prompt,
            "prompt": prompt,
            "raw": raw,
            "usage": usage,
        }
        with self._jsonl_log.open("a") as handle:
            handle.write(json.dumps(record, ensure_ascii=True) + "\n")

    @staticmethod
    def _parse(raw: str) -> SignalResponse:
        payload = json.loads(raw)
        scores_raw = payload["scores"]
        scores = {str(k): float(v) for k, v in scores_raw.items()}
        return SignalResponse(scores=scores, raw=raw)
