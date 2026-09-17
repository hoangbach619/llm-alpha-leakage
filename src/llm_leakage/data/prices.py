"""Daily adjusted-close prices, log returns and forward returns.

Caching to Parquet keeps a run deterministic: the price feed is live and its
history can be revised, so we snapshot it once and read the snapshot thereafter.
No backward filling is ever applied — fabricating a price before a ticker
existed would reintroduce the survivorship bias the universe layer removes.

Prices come from Yahoo (free, no key) but never from yfinance's default HTTP
client alone: Yahoo intermittently IP-blocks plain ``requests`` traffic, serving
an empty body that surfaces as ``JSONDecodeError`` or an empty frame. To stay
robust we fetch through a curl_cffi session that impersonates a recent Chrome
build, which defeats the fingerprint block, and we keep two independent fetch
strategies behind that session (see ``_download_adj_close``).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
import yfinance as yf
from curl_cffi import requests as curl_requests

# Each fetch strategy is retried with fixed exponential backoff (non-random, so a
# successful fetch is cached and the run stays reproducible). If every strategy
# is exhausted we raise loudly rather than letting an empty frame reach the
# parquet cache and silently poison every later run.
_MAX_DOWNLOAD_RETRIES = 4
_DOWNLOAD_BASE_DELAY_SECONDS = 2.0
_HTTP_TIMEOUT_SECONDS = 20

# Recent Chrome fingerprint for curl_cffi. A stable, named target (not "latest")
# so the impersonation does not drift between runs. Final so its type narrows to
# the literal curl_cffi's API expects.
_IMPERSONATE: Final = "chrome"

# Yahoo's chart endpoint — the direct fallback when yfinance's own session
# plumbing fails to push the impersonated session through to the request.
_YAHOO_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"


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
    """Fetch an adjusted-close panel, robust to Yahoo's fingerprint blocking.

    Two free, keyless strategies are tried in order, each behind a Chrome-
    impersonating curl_cffi session and each retried with backoff:

    1. ``yfinance`` (battle-tested multi-index / repair handling) driven by the
       impersonated session;
    2. a direct call to Yahoo's chart endpoint with the same session — the
       fallback for when yfinance's own session plumbing fails to push the
       impersonation through to the request, which happens on a blocked IP.

    Both read Yahoo's ``adjclose``, so the return semantics are identical across
    strategies. Only a non-empty, not-all-NaN frame is returned; a wholly empty
    or all-NaN result is treated as a failed attempt so it is never cached.
    """
    last_error: Exception | None = None
    for strategy in (_fetch_via_yfinance, _fetch_via_yahoo_chart):
        for attempt in range(_MAX_DOWNLOAD_RETRIES):
            try:
                adj_close = strategy(tickers, start, end)
            except (
                Exception
            ) as exc:  # transient block, e.g. JSONDecodeError / HTTP error
                last_error = exc
            else:
                # A non-empty frame with at least one real price is usable even if
                # some tickers are missing — the point-in-time mask handles
                # per-name gaps. Only a wholly empty or all-NaN frame is rejected.
                if not adj_close.empty and not bool(adj_close.isna().all().all()):
                    return adj_close
                last_error = None

            if attempt < _MAX_DOWNLOAD_RETRIES - 1:
                time.sleep(_DOWNLOAD_BASE_DELAY_SECONDS * (2**attempt))

    # Never return (and so never cache) an empty frame: fail loudly so the caller
    # sees a clear cause rather than silently-empty prices on every later run.
    raise RuntimeError(
        f"No usable prices for {len(tickers)} tickers over "
        f"[{start.isoformat()}, {end.isoformat()}] from either Yahoo strategy "
        f"(last error: {last_error!r}). This is usually transient Yahoo "
        "rate-limiting — wait and retry. Refusing to cache an empty frame."
    )


def _new_browser_session() -> curl_requests.Session[Any]:
    """A curl_cffi session impersonating Chrome, to slip past Yahoo's block."""
    return curl_requests.Session(impersonate=_IMPERSONATE)


def _fetch_via_yfinance(
    tickers: tuple[str, ...], start: date, end: date
) -> pd.DataFrame:
    # auto_adjust=False keeps a distinct "Adj Close" column so adjustment is
    # explicit and auditable rather than silently folded into Close. yfinance
    # 0.2.50 accepts a custom ``session=``; we hand it the impersonated one.
    raw = yf.download(
        list(tickers),
        start=start.isoformat(),
        end=end.isoformat(),
        auto_adjust=False,
        progress=False,
        threads=False,  # n_jobs=1: deterministic ordering, no scheduling races
        session=_new_browser_session(),
    )
    return _extract_adj_close(raw, tickers)


def _fetch_via_yahoo_chart(
    tickers: tuple[str, ...], start: date, end: date
) -> pd.DataFrame:
    """Pull adjusted closes straight from Yahoo's chart API per ticker.

    Same data source as yfinance (Yahoo's ``adjclose``), so split/dividend
    adjustment matches exactly — this is purely a more direct transport that the
    impersonated session can reach when yfinance's internal client cannot.
    """
    session = _new_browser_session()
    # The chart endpoint takes unix-second bounds and treats period2 as exclusive,
    # so pad a day to include `end`.
    period1 = int(pd.Timestamp(start).timestamp())
    period2 = int((pd.Timestamp(end) + pd.Timedelta(days=1)).timestamp())
    params = {
        "period1": period1,
        "period2": period2,
        "interval": "1d",
        "events": "div,split",
        "includeAdjustedClose": "true",
    }

    columns: dict[str, pd.Series] = {}
    for ticker in tickers:
        resp = session.get(
            _YAHOO_CHART_URL.format(ticker=ticker),
            params=params,
            timeout=_HTTP_TIMEOUT_SECONDS,
        )
        resp.raise_for_status()
        series = _parse_chart_adjclose(resp.json())
        if series is not None:
            columns[ticker] = series

    if not columns:
        return pd.DataFrame(columns=list(tickers))
    # Stable column order independent of fetch order; tickers with no data become
    # an all-NaN column, exactly as the point-in-time mask expects.
    adj_close = pd.DataFrame(columns).reindex(columns=list(tickers))
    adj_close.index = pd.to_datetime(adj_close.index)
    return adj_close


def _parse_chart_adjclose(payload: dict[str, Any]) -> pd.Series | None:
    """Adjusted-close series from one chart response, or None if it carries none."""
    result = payload.get("chart", {}).get("result")
    if not result:
        return None
    block = result[0]
    timestamps = block.get("timestamp")
    adjclose = block.get("indicators", {}).get("adjclose")
    if not timestamps or not adjclose:
        return None
    values = adjclose[0].get("adjclose")
    if not values:
        return None
    # unit="s" yields tz-naive UTC timestamps; normalize to the trading date to
    # match yfinance's tz-naive daily index.
    index = pd.to_datetime(timestamps, unit="s").normalize()
    return pd.Series(values, index=index, dtype=float)


def _extract_adj_close(raw: pd.DataFrame, tickers: tuple[str, ...]) -> pd.DataFrame:
    """Pull the adjusted-close panel out of a raw yfinance frame.

    Raises ``KeyError`` when the download came back empty (no "Adj Close" level),
    which the caller treats as a failed attempt to retry.
    """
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
    """Log return between the trading days bracketing `as_of` and `as_of + horizon`.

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
