"""API connectors for ALFRED vintages, FRED yields, CBOE/Yahoo market data, and synthetic PIT fixtures."""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from data_pit.schemas import (
    validate_macro_vintages,
    validate_market_etfs,
    validate_rates,
    validate_vol_indices,
)

logger = logging.getLogger(__name__)

FRED_OBSERVATIONS_URL = "https://api.stlouisfed.org/fred/series/observations"
FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"


def _request_with_retry(
    url: str,
    params: dict[str, Any] | None = None,
    max_retries: int = 3,
    backoff_seconds: float = 1.0,
    timeout: int = 30,
) -> requests.Response:
    """Execute an HTTP GET request with exponential backoff."""
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            response = requests.get(url, params=params, timeout=timeout)
            response.raise_for_status()
            return response
        except requests.RequestException as exc:
            last_exc = exc
            sleep_time = backoff_seconds * (2**attempt)
            logger.warning(
                "HTTP request failed (attempt %d/%d) for %s: %s. Retrying in %.1fs.",
                attempt + 1,
                max_retries,
                url,
                exc,
                sleep_time,
            )
            time.sleep(sleep_time)
    assert last_exc is not None
    raise last_exc


class AlfredConnector:
    """Client for downloading bitemporal macroeconomic vintage series from ALFRED/FRED."""

    def __init__(
        self,
        api_key: str | None = None,
        cache_dir: str | Path | None = None,
    ) -> None:
        self.api_key = api_key or os.getenv("FRED_API_KEY")
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def fetch_vintages(
        self,
        series_id: str,
        observation_start: str = "2005-01-01",
        observation_end: str | None = None,
        use_cache: bool = True,
    ) -> pd.DataFrame:
        """Fetch full historical vintages for a macroeconomic series.

        Returns a validated DataFrame with columns:
        [series_id, observation_date, realtime_start, realtime_end, value].
        """
        cache_path = (
            self.cache_dir / f"alfred_{series_id}.parquet" if self.cache_dir else None
        )
        if use_cache and cache_path and cache_path.exists():
            return validate_macro_vintages(pd.read_parquet(cache_path))

        if not self.api_key:
            raise RuntimeError(
                "FRED_API_KEY environment variable is required to query ALFRED vintages."
            )

        params: dict[str, Any] = {
            "series_id": series_id,
            "api_key": self.api_key,
            "file_type": "json",
            "observation_start": observation_start,
            "realtime_start": "1776-07-04",
            "realtime_end": "9999-12-31",
            "output_type": 2,
        }
        if observation_end:
            params["observation_end"] = observation_end

        # FRED output_type=1 returns standard vintage records with realtime_start/realtime_end
        params["output_type"] = 1
        response = _request_with_retry(FRED_OBSERVATIONS_URL, params=params)
        payload = response.json()
        observations = payload.get("observations", [])

        records: list[dict[str, Any]] = []
        for obs in observations:
            raw_val = obs.get("value", ".")
            if raw_val in (".", "", None):
                continue
            obs_date = pd.Timestamp(obs["date"])
            rt_start = pd.Timestamp(obs["realtime_start"])
            rt_end_str = obs.get("realtime_end", "2099-12-31")
            rt_end = (
                pd.Timestamp("2099-12-31")
                if rt_end_str.startswith("9999")
                else pd.Timestamp(rt_end_str)
            )
            # Enforce non-negative publication lag if historical backfills precede obs_date
            if rt_start < obs_date:
                rt_start = obs_date
            if rt_end < rt_start:
                rt_end = rt_start
            records.append(
                {
                    "series_id": series_id,
                    "observation_date": obs_date,
                    "realtime_start": rt_start,
                    "realtime_end": rt_end,
                    "value": float(raw_val),
                }
            )

        df = pd.DataFrame(records)
        if df.empty:
            return pd.DataFrame(
                columns=[
                    "series_id",
                    "observation_date",
                    "realtime_start",
                    "realtime_end",
                    "value",
                ]
            )

        df = df.drop_duplicates(
            subset=["series_id", "observation_date", "realtime_start"], keep="last"
        )
        validated = validate_macro_vintages(df)
        if cache_path:
            validated.to_parquet(cache_path, index=False)
        return validated


class FredRatesConnector:
    """Client for downloading daily US Treasury constant-maturity yields from FRED."""

    def __init__(
        self,
        api_key: str | None = None,
        cache_dir: str | Path | None = None,
    ) -> None:
        self.api_key = api_key or os.getenv("FRED_API_KEY")
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def fetch_yield_series(
        self,
        series_ids: list[str],
        start_date: str = "2005-01-01",
        end_date: str | None = None,
        use_cache: bool = True,
    ) -> pd.DataFrame:
        """Fetch daily Treasury yield series and return a validated long-format DataFrame."""
        frames: list[pd.DataFrame] = []
        for series_id in series_ids:
            cache_path = (
                self.cache_dir / f"fred_{series_id}.parquet" if self.cache_dir else None
            )
            if use_cache and cache_path and cache_path.exists():
                frames.append(pd.read_parquet(cache_path))
                continue

            if self.api_key:
                params: dict[str, Any] = {
                    "series_id": series_id,
                    "api_key": self.api_key,
                    "file_type": "json",
                    "observation_start": start_date,
                }
                if end_date:
                    params["observation_end"] = end_date
                resp = _request_with_retry(FRED_OBSERVATIONS_URL, params=params)
                obs = resp.json().get("observations", [])
                rows = [
                    {
                        "date": pd.Timestamp(o["date"]),
                        "series_id": series_id,
                        "value": float(o["value"]),
                    }
                    for o in obs
                    if o.get("value") not in (".", "", None)
                ]
                sdf = pd.DataFrame(rows)
            else:
                params = {"id": series_id, "cosd": start_date}
                if end_date:
                    params["coed"] = end_date
                resp = _request_with_retry(FRED_CSV_URL, params=params)
                raw = pd.read_csv(StringIO(resp.text))
                date_col = raw.columns[0]
                val_col = raw.columns[1]
                raw[val_col] = pd.to_numeric(raw[val_col], errors="coerce")
                raw = raw.dropna(subset=[val_col])
                sdf = pd.DataFrame(
                    {
                        "date": pd.to_datetime(raw[date_col]),
                        "series_id": series_id,
                        "value": raw[val_col].astype(float),
                    }
                )

            if cache_path and not sdf.empty:
                sdf.to_parquet(cache_path, index=False)
            frames.append(sdf)

        combined = (
            pd.concat(frames, ignore_index=True)
            if frames
            else pd.DataFrame(columns=["date", "series_id", "value"])
        )
        return validate_rates(combined)


class MarketDataConnector:
    """Client for downloading ETF OHLCV and implied volatility indices via Yahoo Finance."""

    def __init__(self, cache_dir: str | Path | None = None) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def fetch_etfs(
        self,
        tickers: list[str],
        start_date: str = "2005-01-01",
        end_date: str | None = None,
        use_cache: bool = True,
    ) -> pd.DataFrame:
        """Download daily OHLCV for Treasury and equity ETFs."""
        import yfinance as yf

        frames: list[pd.DataFrame] = []
        for ticker in tickers:
            cache_path = (
                self.cache_dir / f"etf_{ticker}.parquet" if self.cache_dir else None
            )
            if use_cache and cache_path and cache_path.exists():
                frames.append(pd.read_parquet(cache_path))
                continue

            hist = yf.download(
                ticker,
                start=start_date,
                end=end_date,
                auto_adjust=False,
                progress=False,
            )
            if hist.empty:
                logger.warning("No ETF data returned for ticker %s.", ticker)
                continue

            if isinstance(hist.columns, pd.MultiIndex):
                hist.columns = hist.columns.get_level_values(0)

            hist = hist.reset_index()
            date_col = "Date" if "Date" in hist.columns else hist.columns[0]
            adj_col = "Adj Close" if "Adj Close" in hist.columns else "Close"
            sdf = pd.DataFrame(
                {
                    "date": pd.to_datetime(hist[date_col]).dt.tz_localize(None),
                    "ticker": ticker,
                    "open": hist["Open"].astype(float),
                    "high": hist["High"].astype(float),
                    "low": hist["Low"].astype(float),
                    "close": hist["Close"].astype(float),
                    "adj_close": hist[adj_col].astype(float),
                    "volume": hist["Volume"].fillna(0.0).astype(float),
                }
            ).dropna(subset=["open", "high", "low", "close", "adj_close"])

            if cache_path and not sdf.empty:
                sdf.to_parquet(cache_path, index=False)
            frames.append(sdf)

        combined = (
            pd.concat(frames, ignore_index=True)
            if frames
            else pd.DataFrame(
                columns=[
                    "date",
                    "ticker",
                    "open",
                    "high",
                    "low",
                    "close",
                    "adj_close",
                    "volume",
                ]
            )
        )
        return validate_market_etfs(combined)

    def fetch_vol_indices(
        self,
        ticker_map: dict[str, str],
        start_date: str = "2005-01-01",
        end_date: str | None = None,
        use_cache: bool = True,
    ) -> pd.DataFrame:
        """Download daily volatility and tail-risk indices (e.g., VIX, MOVE, SKEW)."""
        import yfinance as yf

        frames: list[pd.DataFrame] = []
        for canonical_name, yahoo_ticker in ticker_map.items():
            cache_path = (
                self.cache_dir / f"vol_{canonical_name}.parquet"
                if self.cache_dir
                else None
            )
            if use_cache and cache_path and cache_path.exists():
                frames.append(pd.read_parquet(cache_path))
                continue

            hist = yf.download(
                yahoo_ticker,
                start=start_date,
                end=end_date,
                auto_adjust=False,
                progress=False,
            )
            if hist.empty:
                logger.warning(
                    "No volatility index data returned for %s (%s).",
                    canonical_name,
                    yahoo_ticker,
                )
                continue

            if isinstance(hist.columns, pd.MultiIndex):
                hist.columns = hist.columns.get_level_values(0)

            hist = hist.reset_index()
            date_col = "Date" if "Date" in hist.columns else hist.columns[0]
            sdf = pd.DataFrame(
                {
                    "date": pd.to_datetime(hist[date_col]).dt.tz_localize(None),
                    "ticker": canonical_name,
                    "value": hist["Close"].astype(float),
                }
            ).dropna(subset=["value"])

            if cache_path and not sdf.empty:
                sdf.to_parquet(cache_path, index=False)
            frames.append(sdf)

        combined = (
            pd.concat(frames, ignore_index=True)
            if frames
            else pd.DataFrame(columns=["date", "ticker", "value"])
        )
        return validate_vol_indices(combined)


@dataclass(frozen=True)
class SyntheticDatasetBundle:
    """Container holding all synthetic multi-asset and bitemporal macro tables."""

    macro_vintages: pd.DataFrame
    rates: pd.DataFrame
    market_etfs: pd.DataFrame
    vol_indices: pd.DataFrame


class SyntheticPITDataGenerator:
    """Deterministic multi-asset & bitemporal macro generator for offline testing and CI."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed

    def generate(
        self,
        start_date: str = "2018-01-02",
        n_days: int = 600,
    ) -> SyntheticDatasetBundle:
        """Generate realistic correlated rates, ETFs, vol indices, and revised macro vintages."""
        rng = np.random.default_rng(self.seed)
        dates = pd.bdate_range(start=start_date, periods=n_days)

        # 1. Dynamic Nelson-Siegel latent factors (Level, Slope, Curvature) with GARCH-like vol clustering
        vol_state = np.zeros(n_days)
        vol_state[0] = 0.05
        level = np.zeros(n_days)
        slope = np.zeros(n_days)
        curvature = np.zeros(n_days)
        level[0], slope[0], curvature[0] = 3.2, -0.8, 0.4

        for t in range(1, n_days):
            shock = rng.normal()
            vol_state[t] = np.sqrt(
                0.0002 + 0.12 * (vol_state[t - 1] * shock) ** 2 + 0.82 * vol_state[t - 1] ** 2
            )
            level[t] = np.clip(
                level[t - 1] + 0.002 * (3.5 - level[t - 1]) + vol_state[t] * rng.normal(),
                0.5,
                8.0,
            )
            slope[t] = np.clip(
                0.99 * slope[t - 1] + 0.5 * vol_state[t] * rng.normal(), -3.0, 3.0
            )
            curvature[t] = np.clip(
                0.98 * curvature[t - 1] + 0.6 * vol_state[t] * rng.normal(), -3.0, 3.0
            )

        lam = 0.0609
        maturities = {"DGS2": 2.0, "DGS5": 5.0, "DGS10": 10.0, "DGS30": 30.0}
        rate_rows: list[dict[str, Any]] = []
        dgs10_series = np.zeros(n_days)

        for series_id, tau in maturities.items():
            f1 = (1.0 - np.exp(-lam * tau)) / (lam * tau)
            f2 = f1 - np.exp(-lam * tau)
            noise = rng.normal(0.0, 0.01, size=n_days)
            y_vals = np.clip(level + slope * f1 + curvature * f2 + noise, 0.1, 10.0)
            if series_id == "DGS10":
                dgs10_series = y_vals
            for dt, val in zip(dates, y_vals, strict=True):
                rate_rows.append({"date": dt, "series_id": series_id, "value": float(val)})

        rates_df = validate_rates(pd.DataFrame(rate_rows))

        # 2. Volatility indices (VIX, MOVE, SKEW) linked to latent vol_state
        vix = np.clip(12.0 + 180.0 * vol_state + rng.normal(0.0, 1.0, size=n_days), 9.0, 85.0)
        move = np.clip(
            55.0 + 900.0 * vol_state + rng.normal(0.0, 4.0, size=n_days), 40.0, 220.0
        )
        skew = np.clip(125.0 + 60.0 * vol_state + rng.normal(0.0, 3.0, size=n_days), 100.0, 170.0)
        vol_rows: list[dict[str, Any]] = []
        for ticker, arr in [("VIX", vix), ("MOVE", move), ("SKEW", skew)]:
            for dt, val in zip(dates, arr, strict=True):
                vol_rows.append({"date": dt, "ticker": ticker, "value": float(val)})
        vol_df = validate_vol_indices(pd.DataFrame(vol_rows))

        # 3. ETFs (SHY, IEF, TLT, SPY) with duration sensitivity to yield changes
        dy10 = np.diff(dgs10_series, prepend=dgs10_series[0]) / 100.0
        etf_specs = {
            "SHY": {"duration": 1.9, "base_price": 82.0, "base_vol": 2_500_000.0, "eq_beta": 0.0},
            "IEF": {"duration": 7.5, "base_price": 98.0, "base_vol": 6_000_000.0, "eq_beta": 0.0},
            "TLT": {"duration": 17.0, "base_price": 105.0, "base_vol": 18_000_000.0, "eq_beta": 0.0},
            "SPY": {"duration": 0.0, "base_price": 350.0, "base_vol": 70_000_000.0, "eq_beta": 1.0},
        }
        eq_ret = 0.00035 + 0.18 * vol_state * rng.normal(size=n_days)
        etf_rows: list[dict[str, Any]] = []
        for ticker, spec in etf_specs.items():
            carry = 0.00012 if spec["duration"] > 0 else 0.0
            idio = rng.normal(0.0, 0.0015 + 0.01 * vol_state, size=n_days)
            ret = carry - spec["duration"] * dy10 + spec["eq_beta"] * eq_ret + idio
            ret = np.clip(ret, -0.15, 0.15)
            close = spec["base_price"] * np.exp(np.cumsum(ret))
            open_p = close * (1.0 + rng.normal(0.0, 0.001, size=n_days))
            high = np.maximum(open_p, close) * (1.0 + np.abs(rng.normal(0.0, 0.002, size=n_days)))
            low = np.minimum(open_p, close) * (1.0 - np.abs(rng.normal(0.0, 0.002, size=n_days)))
            volume = spec["base_vol"] * np.exp(rng.normal(0.0, 0.25, size=n_days))
            for idx, dt in enumerate(dates):
                etf_rows.append(
                    {
                        "date": dt,
                        "ticker": ticker,
                        "open": float(open_p[idx]),
                        "high": float(high[idx]),
                        "low": float(low[idx]),
                        "close": float(close[idx]),
                        "adj_close": float(close[idx]),
                        "volume": float(volume[idx]),
                    }
                )
        etf_df = validate_market_etfs(pd.DataFrame(etf_rows))

        # 4. Bitemporal Macroeconomic Vintages (PAYEMS, CPIAUCSL, DFF) with realistic revisions
        macro_rows: list[dict[str, Any]] = []
        month_starts = pd.date_range(
            start=dates[0] - pd.DateOffset(months=15),
            end=dates[-1],
            freq="MS",
        )
        payems_level = 150_000.0
        cpi_level = 250.0
        for obs_dt in month_starts:
            # PAYEMS: initial release ~35 days after month start, revised 30 days later
            payems_level += 180.0 + float(rng.normal(0.0, 90.0))
            rev1_payems = payems_level + float(rng.normal(0.0, 35.0))
            rt1 = obs_dt + pd.Timedelta(days=35)
            rt2 = rt1 + pd.Timedelta(days=30)
            macro_rows.append(
                {
                    "series_id": "PAYEMS",
                    "observation_date": obs_dt,
                    "realtime_start": rt1,
                    "realtime_end": rt2 - pd.Timedelta(days=1),
                    "value": payems_level,
                }
            )
            macro_rows.append(
                {
                    "series_id": "PAYEMS",
                    "observation_date": obs_dt,
                    "realtime_start": rt2,
                    "realtime_end": pd.Timestamp("2099-12-31"),
                    "value": rev1_payems,
                }
            )

            # CPIAUCSL: initial release ~42 days after month start, revised 60 days later
            cpi_level *= 1.0 + 0.0022 + float(rng.normal(0.0, 0.0015))
            rev1_cpi = cpi_level * (1.0 + float(rng.normal(0.0, 0.0005)))
            cpi_rt1 = obs_dt + pd.Timedelta(days=42)
            cpi_rt2 = cpi_rt1 + pd.Timedelta(days=60)
            macro_rows.append(
                {
                    "series_id": "CPIAUCSL",
                    "observation_date": obs_dt,
                    "realtime_start": cpi_rt1,
                    "realtime_end": cpi_rt2 - pd.Timedelta(days=1),
                    "value": cpi_level,
                }
            )
            macro_rows.append(
                {
                    "series_id": "CPIAUCSL",
                    "observation_date": obs_dt,
                    "realtime_start": cpi_rt2,
                    "realtime_end": pd.Timestamp("2099-12-31"),
                    "value": rev1_cpi,
                }
            )

        # DFF: daily effective fed funds rate with 1-day publication lag
        dff_val = np.clip(level - 0.5, 0.05, 7.0)
        for dt, val in zip(dates, dff_val, strict=True):
            macro_rows.append(
                {
                    "series_id": "DFF",
                    "observation_date": dt,
                    "realtime_start": dt + pd.Timedelta(days=1),
                    "realtime_end": pd.Timestamp("2099-12-31"),
                    "value": float(val),
                }
            )

        macro_df = validate_macro_vintages(pd.DataFrame(macro_rows))
        return SyntheticDatasetBundle(
            macro_vintages=macro_df,
            rates=rates_df,
            market_etfs=etf_df,
            vol_indices=vol_df,
        )
