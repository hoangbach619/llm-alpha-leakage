"""Typed model registry loaded from ``configs/models.yaml``.

The registry is configuration, not code: each subject records the exact hosted
model id, the serving provider, the parameter count, the licence, the
documented training-data cutoff and — critically — the SOURCE for that cutoff
(model card URL or technical report), so a reader can audit the pre/post
boundary of every subject without trusting this repository.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Final

import yaml


@dataclass(frozen=True)
class ProviderInfo:
    """How to reach one OpenAI-compatible serving provider."""

    base_url: str
    api_key_env: str


# Every provider here exposes an OpenAI-compatible Chat Completions endpoint,
# so one client implementation serves all of them. The env var name is the
# single place a key is read from; nothing in this package loads a .env.
PROVIDERS: Final[dict[str, ProviderInfo]] = {
    "together": ProviderInfo("https://api.together.xyz/v1", "TOGETHER_API_KEY"),
    "openrouter": ProviderInfo("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "groq": ProviderInfo("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    # Google exposes an OpenAI-compatible shim over the Gemini API, so a Gemini
    # subject needs no separate client and its responses share the one cache.
    "google": ProviderInfo(
        "https://generativelanguage.googleapis.com/v1beta/openai/", "GOOGLE_API_KEY"
    ),
}


@dataclass(frozen=True)
class ModelSpec:
    """One registered subject model and the provenance of its cutoff."""

    key: str  # short slug; also names configs/<key>.yaml and results/<key>.json
    provider: str  # one of PROVIDERS
    model_id: str  # exact hosted id passed to the API and mixed into cache keys
    parameters_b: float  # parameter count in billions (total, for MoE)
    licence: str
    training_cutoff: date  # documented cutoff, end of the stated month
    cutoff_source: str  # URL of the model card / technical report stating it
    cutoff_quote: str  # verbatim quote from that source
    # Prices per 1M tokens on the registered provider, for cost projection
    # before a run. 0.0 means not applicable (e.g. an already-cached subject).
    usd_per_mtok_in: float
    usd_per_mtok_out: float
    notes: str
    # Whether the provider still serves this id. Hosted models are retired
    # without notice, and a retired subject cannot be re-run at any price — its
    # cached responses become the only record. Marking that in the registry
    # keeps a reproduction attempt from silently reporting an empty panel, and
    # keeps the paper honest about which subjects a reader can regenerate.
    available: bool = True

    def validate(self) -> None:
        """Reject a subject whose provenance or pricing is malformed."""
        if self.provider not in PROVIDERS:
            raise ValueError(
                f"model {self.key!r}: unknown provider {self.provider!r}; "
                f"expected one of {sorted(PROVIDERS)}"
            )
        if self.parameters_b <= 0:
            raise ValueError(f"model {self.key!r}: parameters_b must be positive")
        if not self.cutoff_source.startswith(("http://", "https://")):
            raise ValueError(
                f"model {self.key!r}: cutoff_source must be a URL, got "
                f"{self.cutoff_source!r}"
            )
        if min(self.usd_per_mtok_in, self.usd_per_mtok_out) < 0:
            raise ValueError(f"model {self.key!r}: token prices cannot be negative")

    @property
    def provider_info(self) -> ProviderInfo:
        """Base URL and key variable for the provider serving this subject."""
        return PROVIDERS[self.provider]


def load_registry(path: str | Path) -> dict[str, ModelSpec]:
    """Load and validate the model registry, keyed by model slug."""
    raw = yaml.safe_load(Path(path).read_text())
    models_raw = raw["models"]

    registry: dict[str, ModelSpec] = {}
    for key, item in models_raw.items():
        spec = ModelSpec(
            key=str(key),
            provider=str(item["provider"]),
            model_id=str(item["model_id"]),
            parameters_b=float(item["parameters_b"]),
            licence=str(item["licence"]),
            training_cutoff=date.fromisoformat(item["training_cutoff"]),
            cutoff_source=str(item["cutoff_source"]),
            cutoff_quote=str(item["cutoff_quote"]),
            usd_per_mtok_in=float(item.get("usd_per_mtok_in", 0.0)),
            usd_per_mtok_out=float(item.get("usd_per_mtok_out", 0.0)),
            notes=str(item.get("notes", "")),
            available=bool(item.get("available", True)),
        )
        spec.validate()
        registry[spec.key] = spec
    return registry
