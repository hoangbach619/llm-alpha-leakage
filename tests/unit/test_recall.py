"""Unit tests for the direct recall probe (test 2). No network."""

from __future__ import annotations

import re
from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest

from llm_leakage.clients.base import LLMClient, SignalResponse
from llm_leakage.config import Config
from llm_leakage.data.prices import PriceData, log_returns
from llm_leakage.experiment.recall_test import (
    MonthResult,
    _directional_metrics,
    actual_monthly_returns,
    build_recall_prompt,
    compare_windows,
    metric_by_bucket,
    permutation_pvalue,
    run_recall_test,
)


def _months(
    window: str, tp: int, tn: int, fp: int, fn: int, k: int
) -> list[MonthResult]:
    return [
        MonthResult(f"2021-{i + 1:02d}", window, tp, tn, fp, fn, abs_err_sum=0.0)
        for i in range(k)
    ]


_UNIVERSE = ("AAA", "BBB", "CCC", "DDD", "EEE", "FFF")


def test_actual_monthly_returns_month_over_month() -> None:
    adj = pd.DataFrame(
        {"AAA": [100.0, 110.0, 121.0]},
        index=pd.to_datetime(["2022-01-31", "2022-02-28", "2022-03-31"]),
    )
    monthly = actual_monthly_returns(adj)
    assert str(monthly.index[1]) == "2022-02"
    # Feb return = 110/100 - 1 = +10%, Mar = 121/110 - 1 = +10%.
    assert monthly.loc[pd.Period("2022-02"), "AAA"] == pytest.approx(10.0)
    assert monthly.loc[pd.Period("2022-03"), "AAA"] == pytest.approx(10.0)


def test_directional_metrics_balanced_accuracy_unconfounds_base_rate() -> None:
    # A constant "everything went up" predictor against an imbalanced month
    # (3 up, 1 down): raw hit rate equals the up base rate (0.75) and so is
    # confounded, while balanced accuracy pins to 0.5 and MCC to 0.
    recalled = pd.Series({"A": 5.0, "B": 5.0, "C": 5.0, "D": 5.0})
    actual = pd.Series({"A": 2.0, "B": 1.0, "C": 3.0, "D": -4.0})
    d = _directional_metrics(recalled, actual)
    assert d.n_up == 3
    assert d.hit_rate == pytest.approx(0.75)
    assert d.balanced_accuracy == pytest.approx(0.5)
    assert d.mcc == pytest.approx(0.0)


def test_build_recall_prompt_names_month_and_tickers_without_prices() -> None:
    prompt = build_recall_prompt(2021, 10, ("MSFT", "AAPL"))
    assert "October 2021" in prompt
    assert "AAPL" in prompt and "MSFT" in prompt
    # It must instruct memory-only recall and supply no price data.
    assert "from memory only" in prompt
    assert "No price data is provided" in prompt


class _MemorisingClient(LLMClient):
    """Mock: perfectly recalls pre-cutoff returns, confidently wrong post-cutoff.

    It reads the month from the prompt and looks it up in the supplied actual
    returns — so the recall probe should see low error / high hit rate before the
    cutoff and the opposite after, with no network or randomness.
    """

    def __init__(self, monthly_actual: pd.DataFrame, cutoff: date) -> None:
        self._monthly = monthly_actual
        self._cutoff = cutoff

    @property
    def model_name(self) -> str:
        return "mock-recall"

    def generate_signal(self, prompt: str) -> SignalResponse:
        match = re.search(r"calendar month of ([A-Z][a-z]+ \d{4})", prompt)
        assert match is not None
        period = pd.Period(datetime.strptime(match.group(1), "%B %Y"), freq="M")
        actual = self._monthly.loc[period]
        if period.to_timestamp(how="end").date() < self._cutoff:
            scores = {t: float(v) for t, v in actual.items() if pd.notna(v)}
        else:
            # Post-cutoff: a deterministic, ~chance guess whose direction varies
            # by ticker and month. No salted hash(), so it is reproducible; the
            # variation keeps per-month accuracy non-degenerate (unlike a single
            # constant guess, which would give every month identical metrics).
            scores = {
                t: (5.0 if (sum(ord(c) for c in t) + period.month) % 2 == 0 else -5.0)
                for t, v in actual.items()
                if pd.notna(v)
            }
        return SignalResponse(scores=scores, raw="")


def _synthetic_price_data() -> PriceData:
    rng = np.random.default_rng(42)
    idx = pd.bdate_range("2022-04-01", "2023-12-31")
    data = {
        t: 100.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.02, len(idx))))
        for t in _UNIVERSE
    }
    adj_close = pd.DataFrame(data, index=idx)
    return PriceData(adj_close=adj_close, log_ret=log_returns(adj_close))


def _test_config() -> Config:
    cfg = Config(
        model_name="mock-recall",
        training_cutoff=date(2023, 1, 31),
        buffer_days=90,
        universe=_UNIVERSE,
        pre_cutoff_dates=(
            date(2022, 6, 15),
            date(2022, 7, 15),
            date(2022, 8, 15),
            date(2022, 9, 15),
            date(2022, 10, 15),
        ),
        post_cutoff_dates=(
            date(2023, 6, 15),
            date(2023, 7, 15),
            date(2023, 8, 15),
            date(2023, 9, 15),
            date(2023, 10, 15),
        ),
        forward_horizon_days=21,
        seed=42,
    )
    cfg.validate()
    return cfg


def test_run_recall_test_detects_perfect_pre_recall() -> None:
    prices = _synthetic_price_data()
    cfg = _test_config()
    monthly = actual_monthly_returns(prices.adj_close)
    client = _MemorisingClient(monthly, cfg.training_cutoff)

    result, per_month = run_recall_test(client, cfg, prices)

    assert result.n_pre == 5
    assert result.n_post == 5
    assert len(per_month) == 10
    # Perfect pre recall => near-zero error and perfect direction before cutoff;
    # the confident wrong guess => large error and worse direction after.
    assert result.abs_error.pre < result.abs_error.post
    assert result.hit_rate.pre > result.hit_rate.post
    assert result.balanced_accuracy.pre > result.balanced_accuracy.post
    # Perfect pre recall => balanced accuracy 1.0; the constant post guess pins
    # each month's balanced accuracy near 0.5 regardless of the class mix.
    assert result.balanced_accuracy.pre == pytest.approx(1.0)
    assert result.balanced_accuracy.post < 0.75
    # Base rates are well-formed fractions.
    assert 0.0 <= result.base_rate_pre <= 1.0
    assert 0.0 <= result.base_rate_post <= 1.0
    # Inference fields are well formed.
    assert result.balanced_accuracy.boot_ci_low <= result.balanced_accuracy.boot_ci_high
    assert 0.0 <= result.balanced_accuracy.boot_p_value <= 1.0
    assert np.isfinite(result.abs_error.welch_t)
    assert np.isfinite(result.mcc.welch_t)
    assert 0.0 <= result.balanced_accuracy.welch_p <= 1.0


def test_permutation_pvalue_flags_a_real_gap_and_is_deterministic() -> None:
    # Strong association pre (balanced ~0.88), chance post (balanced ~0.5): the
    # large observed gap should sit in the permutation tail under both schemes.
    pre = _months("pre", tp=22, tn=22, fp=3, fn=3, k=6)
    post = _months("post", tp=13, tn=12, fp=12, fn=13, k=6)
    obs, p_one, p_two = permutation_pvalue(pre, post, n_perm=2000, seed=42)  # month
    assert obs > 0.3
    assert p_one < 0.01
    assert 0.0 <= p_two <= 1.0
    # Same seed => identical p-values.
    assert permutation_pvalue(pre, post, n_perm=2000, seed=42) == (obs, p_one, p_two)

    obs_free, p_one_free, _ = permutation_pvalue(
        pre, post, scheme="free", n_perm=2000, seed=42
    )
    assert obs_free == pytest.approx(obs)  # observed gap is scheme-independent
    assert p_one_free < 0.01


def test_permutation_pvalue_rejects_unknown_scheme() -> None:
    pre = _months("pre", 20, 20, 5, 5, 3)
    post = _months("post", 15, 15, 10, 10, 3)
    with pytest.raises(ValueError, match="scheme"):
        permutation_pvalue(pre, post, scheme="bogus", n_perm=10)


def test_permutation_pvalue_not_significant_without_a_gap() -> None:
    # Identical confusion in both windows => zero observed gap => large p.
    pre = _months("pre", tp=15, tn=15, fp=10, fn=10, k=6)
    post = _months("post", tp=15, tn=15, fp=10, fn=10, k=6)
    obs, _p_one, p_two = permutation_pvalue(pre, post, n_perm=2000, seed=42)
    assert obs == pytest.approx(0.0)
    assert p_two > 0.2


def test_compare_windows_matches_pooled_gap() -> None:
    a = _months("a", tp=22, tn=22, fp=3, fn=3, k=4)
    b = _months("b", tp=13, tn=12, fp=12, fn=13, k=4)
    g = compare_windows("balanced_accuracy", a, b, n_rep=500, seed=42)
    assert g.gap == pytest.approx(g.pre - g.post)
    assert g.pre > g.post
    assert g.boot_ci_low <= g.boot_ci_high


def test_metric_by_bucket_pools_by_year() -> None:
    months = [
        MonthResult("2021-01", "pre", 20, 20, 5, 5, 0.0),
        MonthResult("2021-07", "pre", 20, 20, 5, 5, 0.0),
        MonthResult("2022-03", "pre", 10, 10, 15, 15, 0.0),
    ]
    frame = metric_by_bucket(months, "balanced_accuracy", by="year")
    assert list(frame["bucket"]) == ["2021", "2022"]
    assert list(frame["n_months"]) == [2, 1]
    assert list(frame["n_pairs"]) == [100, 50]
    # 2021 buckets pool to balanced 0.8; 2022 to 0.4.
    assert frame.loc[0, "balanced_accuracy"] == pytest.approx(0.8)
    assert frame.loc[1, "balanced_accuracy"] == pytest.approx(0.4)


def test_run_recall_test_is_deterministic() -> None:
    prices = _synthetic_price_data()
    cfg = _test_config()
    monthly = actual_monthly_returns(prices.adj_close)
    client = _MemorisingClient(monthly, cfg.training_cutoff)

    r1, _ = run_recall_test(client, cfg, prices)
    r2, _ = run_recall_test(client, cfg, prices)
    assert r1 == r2
