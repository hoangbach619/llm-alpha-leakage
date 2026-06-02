"""Daily adjusted-close prices, log returns and forward returns via yfinance.

Caching to Parquet keeps a run deterministic: yfinance is a live feed whose
history can be revised, so we snapshot it once and read the snapshot thereafter.
No backward filling is ever applied — fabricating a price before a ticker
existed would reintroduce the survivorship bias the universe layer removes.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf


@dataclass(frozen=True)
class PriceData:
    """Adjusted closes and the log returns derived from them."""

    adj_close: pd.DataFrame  # index: date, columns: ticker
    log_ret: pd.DataFrame  # index: date, columns: ticker

    @property
    def available_from(self) -> pd.Series:
        """First date each ticker has a real price (the point-in-time mask)."""
        return available_from_mask(self.adj_close)


def load_prices(
    tickers: tuple[str, ...],
    start: date,
    end: date,
    cache_dir: str | Path = "data_cache/prices",
) -> PriceData:
    """Load adjusted-close prices for `tickers` over [start, end].

    The cache key is the ticker set and date span, so widening the range or the
    universe correctly triggers a refetch while an unchanged request is served
    from disk.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = f"{'-'.join(sorted(tickers))}_{start.isoformat()}_{end.isoformat()}"
    cache_path = cache_dir / f"{key}.parquet"

    if cache_path.exists():
        adj_close = pd.read_parquet(cache_path)
    else:
        adj_close = _download_adj_close(tickers, start, end)
        adj_close.to_parquet(cache_path)

    return PriceData(adj_close=adj_close, log_ret=log_returns(adj_close))


def _download_adj_close(
    tickers: tuple[str, ...], start: date, end: date
) -> pd.DataFrame:
    # auto_adjust=False keeps a distinct "Adj Close" column so adjustment is
    # explicit and auditable rather than silently folded into Close.
    raw = yf.download(
        list(tickers),
        start=start.isoformat(),
        end=end.isoformat(),
        auto_adjust=False,
        progress=False,
        threads=False,  # n_jobs=1: deterministic ordering, no scheduling races
    )
    adj_close = raw["Adj Close"]
    if isinstance(adj_close, pd.Series):  # single-ticker frames collapse a level
        adj_close = adj_close.to_frame(name=tickers[0])
    # Stable column order independent of yfinance's return order.
    adj_close = adj_close.reindex(columns=list(tickers))
    adj_close.index = pd.to_datetime(adj_close.index)
    return adj_close


def log_returns(adj_close: pd.DataFrame) -> pd.DataFrame:
    """Daily log returns; NaN wherever a price is missing (never filled)."""
    return np.log(adj_close / adj_close.shift(1))


def available_from_mask(adj_close: pd.DataFrame) -> pd.Series:
    """Map ticker -> first date with a non-NaN price."""
    return adj_close.apply(lambda col: col.first_valid_index())


def forward_log_return(
    adj_close: pd.DataFrame, as_of: date, horizon_days: int
) -> pd.Series:
    """Log return from the first trading day on/after `as_of` to on/after `as_of + horizon`.

    Calendar dates rarely land on trading days, so we snap each endpoint forward
    to the next available close. A ticker without both endpoints yields NaN and
    is dropped by the caller — we never invent the missing leg.
    """
    idx = adj_close.index
    start_ts = pd.Timestamp(as_of)
    end_ts = start_ts + pd.Timedelta(days=horizon_days)

    start_pos = idx.searchsorted(start_ts, side="left")
    end_pos = idx.searchsorted(end_ts, side="left")
    if start_pos >= len(idx) or end_pos >= len(idx):
        return pd.Series(np.nan, index=adj_close.columns)

    p0 = adj_close.iloc[start_pos]
    p1 = adj_close.iloc[end_pos]
    return np.log(p1 / p0)
