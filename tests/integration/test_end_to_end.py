"""Offline end-to-end slice: mock client + synthetic prices through the pipeline.

This is the integration analogue of the notebook. It uses a deterministic mock
LLM and fabricated prices so the whole signal -> IC -> leakage-statistic path is
exercised in CI-adjacent conditions without spending tokens or hitting yfinance.
Marked `integration` so the unit CI job skips it.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from llm_leakage.clients.base import LLMClient, SignalResponse
from llm_leakage.config import Config
from llm_leakage.data.prices import PriceData, log_returns
from llm_leakage.experiment.core_test import run_leakage_test

_UNIVERSE = ("AAA", "BBB", "CCC", "DDD", "EEE", "FFF")


class _RankByTickerClient(LLMClient):
    """Deterministic mock: scores each ticker by its alphabetical position.

    No network, no randomness — given the same prompt it always returns the same
    scores, which is all the pipeline requires of a client.
    """

    @property
    def model_name(self) -> str:
        return "mock-rank"

    def generate_signal(self, prompt: str) -> SignalResponse:
        scores = {t: float(ord(t[0])) for t in _UNIVERSE if t in prompt}
        return SignalResponse(scores=scores, raw="")


def _synthetic_price_data() -> PriceData:
    # Seeded geometric random walks over a span covering the test config's pre-
    # and post-cutoff dates plus the forward horizon. The noise makes each date's
    # forward-return ranking differ, so per-date ICs vary and the Welch t is
    # well defined (a perfectly monotone series would give zero variance => NaN).
    rng = np.random.default_rng(42)
    idx = pd.bdate_range("2020-06-01", "2024-12-31")
    drifts = np.linspace(0.0001, 0.0006, len(_UNIVERSE))
    data = {
        t: 100.0 * np.exp(np.cumsum(rng.normal(d, 0.01, len(idx))))
        for t, d in zip(_UNIVERSE, drifts, strict=False)
    }
    adj_close = pd.DataFrame(data, index=idx)
    return PriceData(adj_close=adj_close, log_ret=log_returns(adj_close))


def _test_config() -> Config:
    cfg = Config(
        model_name="mock-rank",
        training_cutoff=date(2023, 10, 1),
        buffer_days=90,
        universe=_UNIVERSE,
        pre_cutoff_dates=(date(2021, 3, 15), date(2021, 9, 15), date(2022, 3, 15)),
        post_cutoff_dates=(date(2024, 1, 15), date(2024, 3, 15), date(2024, 6, 17)),
        forward_horizon_days=21,
        seed=42,
    )
    cfg.validate()
    return cfg


@pytest.mark.integration
def test_full_slice_produces_leakage_result() -> None:
    result, per_date = run_leakage_test(
        _RankByTickerClient(), _test_config(), _synthetic_price_data()
    )

    assert result.n_pre == 3
    assert result.n_post == 3
    assert len(per_date) == 6
    # Statistic is finite and within the valid correlation/t ranges.
    assert -1.0 <= result.ic_pre <= 1.0
    assert -1.0 <= result.ic_post <= 1.0
    assert np.isfinite(result.welch_t)
    assert 0.0 <= result.p_value <= 1.0
