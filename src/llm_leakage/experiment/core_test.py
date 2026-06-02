"""Core in-window versus out-of-window leakage test.

For each pre-registered prediction date we ask the model for a cross-sectional
signal, score it against the realised forward return with an information
coefficient, then split the per-date ICs by whether the date precedes or follows
the training cutoff. The pre/post gap is the leakage signal.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Literal

import pandas as pd

from llm_leakage.clients.base import LLMClient
from llm_leakage.config import Config
from llm_leakage.data.prices import PriceData, forward_log_return
from llm_leakage.data.universe import tradeable_on
from llm_leakage.experiment.signals import signal_series
from llm_leakage.stats.leakage import (
    LeakageResult,
    information_coefficient,
    leakage_statistic,
)

Window = Literal["pre", "post"]


@dataclass(frozen=True)
class DateResult:
    """The IC and its provenance for a single prediction date."""

    as_of: date
    window: Window
    ic: float
    n_names: int


def _ic_for_date(
    client: LLMClient,
    cfg: Config,
    prices: PriceData,
    as_of: date,
    window: Window,
) -> DateResult:
    tickers = tradeable_on(as_of, cfg.universe, prices.available_from)
    signal = signal_series(client, as_of, tickers, cfg.forward_horizon_days)
    fwd = forward_log_return(prices.adj_close, as_of, cfg.forward_horizon_days)
    ic = information_coefficient(signal, fwd)
    # n_names reflects the overlap that actually fed the IC, for diagnostics.
    overlap = signal.index.intersection(fwd.dropna().index)
    return DateResult(as_of=as_of, window=window, ic=ic, n_names=len(overlap))


def run_leakage_test(
    client: LLMClient, cfg: Config, prices: PriceData
) -> tuple[LeakageResult, list[DateResult]]:
    """Run the full pre/post comparison.

    Returns the headline leakage result alongside per-date detail so a caller can
    inspect which dates drove the gap.
    """
    per_date: list[DateResult] = []
    for as_of in cfg.pre_cutoff_dates:
        per_date.append(_ic_for_date(client, cfg, prices, as_of, "pre"))
    for as_of in cfg.post_cutoff_dates:
        per_date.append(_ic_for_date(client, cfg, prices, as_of, "post"))

    ic_pre = [r.ic for r in per_date if r.window == "pre"]
    ic_post = [r.ic for r in per_date if r.window == "post"]
    result = leakage_statistic(ic_pre, ic_post)
    return result, per_date


def per_date_frame(results: list[DateResult]) -> pd.DataFrame:
    """Tabulate per-date results for display or export."""
    return pd.DataFrame(
        [
            {"as_of": r.as_of, "window": r.window, "ic": r.ic, "n_names": r.n_names}
            for r in results
        ]
    )
