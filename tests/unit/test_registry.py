"""Unit tests for the model registry loader."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from llm_leakage.registry import PROVIDERS, load_registry

_VALID = """\
models:
  qwen2.5-72b-instruct:
    provider: together
    model_id: Qwen/Qwen2.5-72B-Instruct-Turbo
    parameters_b: 72.7
    licence: Qwen licence
    training_cutoff: "2023-10-31"
    cutoff_source: "https://example.com/model-card"
    cutoff_quote: "knowledge cutoff of October 2023"
    usd_per_mtok_in: 1.2
    usd_per_mtok_out: 1.2
    notes: primary extension subject
"""


def test_loads_valid_registry(tmp_path: Path) -> None:
    path = tmp_path / "models.yaml"
    path.write_text(_VALID)
    registry = load_registry(path)
    spec = registry["qwen2.5-72b-instruct"]
    assert spec.model_id == "Qwen/Qwen2.5-72B-Instruct-Turbo"
    assert spec.training_cutoff == date(2023, 10, 31)
    assert spec.provider_info.api_key_env == "TOGETHER_API_KEY"
    assert spec.usd_per_mtok_in == 1.2


def test_unknown_provider_rejected(tmp_path: Path) -> None:
    path = tmp_path / "models.yaml"
    path.write_text(_VALID.replace("provider: together", "provider: nonesuch"))
    with pytest.raises(ValueError, match="unknown provider"):
        load_registry(path)


def test_non_url_cutoff_source_rejected(tmp_path: Path) -> None:
    # The cutoff source is the auditable provenance of the pre/post boundary;
    # a bare claim without a URL is not acceptable.
    path = tmp_path / "models.yaml"
    path.write_text(
        _VALID.replace('"https://example.com/model-card"', '"the model card"')
    )
    with pytest.raises(ValueError, match="must be a URL"):
        load_registry(path)


def test_all_providers_carry_openai_compatible_endpoints() -> None:
    for info in PROVIDERS.values():
        assert info.base_url.startswith("https://")
        assert info.api_key_env.endswith("_API_KEY")


def test_repo_registry_is_valid_if_present() -> None:
    # Once configs/models.yaml exists it must always load cleanly.
    path = Path(__file__).resolve().parent.parent.parent / "configs" / "models.yaml"
    if path.exists():
        registry = load_registry(path)
        assert registry, "registry exists but is empty"
        for spec in registry.values():
            assert spec.cutoff_source.startswith("https://")
