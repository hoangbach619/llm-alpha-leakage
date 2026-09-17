"""The label-free detector must fire on repetition and stay quiet on variety."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from llm_leakage.stats.collapse import (
    assign_segments,
    collapse_statistics,
    estimate_cutoff,
    template_similarity,
)

TICKERS = [f"T{i:02d}" for i in range(20)]


def _panel(
    n_pre: int, n_post: int, seed: int = 0, template_post: bool = True
) -> pd.DataFrame:
    """Months of fresh random orderings, then months of one repeated template."""
    rng = np.random.default_rng(seed)
    template = rng.normal(size=len(TICKERS))
    rows = []
    months = pd.period_range("2022-01", periods=n_pre + n_post, freq="M")
    for i, period in enumerate(months):
        pre = i < n_pre
        if pre:
            values = rng.normal(size=len(TICKERS))
        elif template_post:
            values = template + rng.normal(scale=1e-3, size=len(TICKERS))
        else:
            values = rng.normal(size=len(TICKERS))
        for ticker, v in zip(TICKERS, values, strict=False):
            rows.append(
                {
                    "model_key": "m",
                    "period": period,
                    "ticker": ticker,
                    "window": "pre" if pre else "post",
                    "segment": "pre" if pre else "post",
                    "recalled": float(v),
                    "actual": float(rng.normal()),
                }
            )
    return pd.DataFrame(rows)


def test_template_similarity_separates_repetition_from_variety() -> None:
    """The statistic averages a month against *every* other month, so with half
    the sample varied it tops out near 0.5 rather than 1.0 even when the
    template months are identical. What must hold is the separation."""
    result = collapse_statistics(_panel(12, 12), "m")
    assert result.template_pre == pytest.approx(0.0, abs=0.1)
    assert result.template_post > 0.4
    assert result.template_gap > 0.35


def test_no_collapse_when_the_model_stays_varied() -> None:
    """A model that answers freshly throughout must not be flagged."""
    result = collapse_statistics(_panel(12, 12, template_post=False), "m")
    assert abs(result.template_gap) < 0.3


def test_changepoint_recovers_the_boundary_it_was_given() -> None:
    n_pre = 14
    panel = _panel(n_pre, 14, seed=3)
    est = estimate_cutoff(panel, "m", documented_cutoff=pd.Period("2023-02", freq="M"))
    expected_last_pre = pd.period_range("2022-01", periods=n_pre, freq="M")[-1]
    # The detector sees only responses; it must land within a month of the
    # switch and call it significant.
    assert abs((est.estimated_cutoff - expected_last_pre).n) <= 1
    assert est.p_value < 0.05


def test_detector_never_reads_the_actual_column() -> None:
    """Corrupting realised returns must not move a label-free statistic."""
    panel = _panel(10, 10, seed=7)
    baseline = template_similarity(panel, "m")["template"].to_numpy()
    corrupted = panel.assign(actual=panel["actual"] * -1000.0 + 7.0)
    np.testing.assert_allclose(
        baseline, template_similarity(corrupted, "m")["template"].to_numpy()
    )


def test_assign_segments_splits_only_the_pre_window() -> None:
    panel = _panel(12, 12)
    out = assign_segments(panel, "m", pd.Period("2022-07", freq="M"))
    assert set(out["segment"]) == {"pre_deep", "pre_late", "post"}
    assert (out.loc[out["window"] == "post", "segment"] == "post").all()
    deep = out.loc[out["segment"] == "pre_deep", "period"].max()
    assert deep < pd.Period("2022-07", freq="M")


def test_repetition_by_segment_is_restricted_to_the_segment() -> None:
    """Distinct from template similarity, which averages against the whole grid.

    A perfectly repeated template scores near one within its own segment, where
    the leave-one-out statistic is pulled down by comparisons with the other
    regime.
    """
    from llm_leakage.stats.collapse import repetition_by_segment

    panel = _panel(12, 12)
    result = repetition_by_segment(panel, "m").set_index("segment")
    assert result.loc["post", "repetition"] > 0.95
    assert abs(result.loc["pre", "repetition"]) < 0.15


def test_repetition_handles_a_single_month_segment() -> None:
    from llm_leakage.stats.collapse import repetition_by_segment

    panel = _panel(12, 12)
    panel.loc[panel["period"] == panel["period"].min(), "segment"] = "lonely"
    result = repetition_by_segment(panel, "m").set_index("segment")
    assert np.isnan(result.loc["lonely", "repetition"])
