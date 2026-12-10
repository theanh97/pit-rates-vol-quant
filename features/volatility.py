"""Multi-horizon HAR Realized Volatility features and forward target builders."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_har_volatility_features(
    rates_df: pd.DataFrame,
    primary_series: str = "DGS10",
    windows: tuple[int, int, int] = (1, 5, 22),
    annualize: bool = True,
) -> pd.DataFrame:
    """Compute Heterogeneous Autoregressive (HAR) realized volatility components.

    Uses daily absolute yield changes (in percentage points) or squared yield changes
    averaged over daily, weekly, and monthly horizons strictly up to date t.

    Args:
        rates_df: Wide DataFrame of daily Treasury yields indexed by date.
        primary_series: Yield column used for primary volatility forecasting (default: DGS10).
        windows: Tuple of (daily, weekly, monthly) rolling windows in trading days.
        annualize: Whether to scale volatility by sqrt(252) into annualized bps/pct units.

    Returns:
        DataFrame with daily yield changes, rv_1d, rv_5d, rv_22d, and log_rv components.
    """
    if primary_series not in rates_df.columns:
        raise KeyError(f"Primary rate series '{primary_series}' not found in rates_df.")

    dy = rates_df[primary_series].diff(1)
    # Daily realized variance proxy from squared yield changes (in basis points)
    dy_bps = dy * 100.0
    scale = np.sqrt(252.0) if annualize else 1.0

    d_win, w_win, m_win = windows
    rv_1d = dy_bps.abs() * scale
    rv_5d = np.sqrt((dy_bps**2).rolling(window=w_win, min_periods=w_win).mean()) * scale
    rv_22d = np.sqrt((dy_bps**2).rolling(window=m_win, min_periods=m_win).mean()) * scale

    eps = 1e-6
    out = pd.DataFrame(
        {
            "dy_bps": dy_bps,
            "rv_1d": rv_1d,
            "rv_5d": rv_5d,
            "rv_22d": rv_22d,
            "log_rv_1d": np.log(rv_1d + eps),
            "log_rv_5d": np.log(rv_5d + eps),
            "log_rv_22d": np.log(rv_22d + eps),
        },
        index=rates_df.index,
    )

    if d_win > 1:
        out["rv_1d"] = np.sqrt((dy_bps**2).rolling(window=d_win, min_periods=d_win).mean()) * scale
        out["log_rv_1d"] = np.log(out["rv_1d"] + eps)

    return out


def compute_etf_return_and_vol_features(
    etfs_long: pd.DataFrame,
    calendar_index: pd.DatetimeIndex,
    vol_window: int = 22,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute wide daily ETF returns, realized volatilities, and close prices.

    Args:
        etfs_long: Long-format ETF DataFrame with [date, ticker, adj_close, ...].
        calendar_index: Canonical trading date index.
        vol_window: Rolling window for annualized ETF realized volatility.

    Returns:
        Tuple of (prices_wide, returns_wide, vol_wide).
    """
    prices = (
        etfs_long.pivot(index="date", columns="ticker", values="adj_close")
        .sort_index()
        .reindex(calendar_index)
        .ffill()
    )
    returns = prices.pct_change(1)
    ann_vol = returns.rolling(window=vol_window, min_periods=max(5, vol_window // 2)).std() * np.sqrt(252.0)
    return prices, returns, ann_vol


def build_forward_volatility_target(
    rates_df: pd.DataFrame,
    primary_series: str = "DGS10",
    horizon: int = 5,
    annualize: bool = True,
) -> pd.DataFrame:
    """Build h-day forward realized volatility target and its exact label_end_date.

    For origin date t, the target is the realized volatility over (t+1, ..., t+h),
    and ``label_end_date`` is the trading date at index position t + h.

    Args:
        rates_df: Wide DataFrame of daily Treasury yields indexed by date.
        primary_series: Yield column name.
        horizon: Forecast horizon in trading days.
        annualize: Whether to scale by sqrt(252).

    Returns:
        DataFrame indexed by origin date with columns ['target_rv', 'label_end_date'].
    """
    dy_bps = rates_df[primary_series].diff(1) * 100.0
    scale = np.sqrt(252.0) if annualize else 1.0

    # Forward mean of squared yield changes over [t+1, t+horizon]
    sq = dy_bps**2
    fwd_var = sq.shift(-1).rolling(window=horizon, min_periods=horizon).mean().shift(-(horizon - 1))
    target_rv = np.sqrt(fwd_var) * scale

    dates_series = pd.Series(rates_df.index, index=rates_df.index)
    label_end_date = dates_series.shift(-horizon)

    return pd.DataFrame(
        {
            "target_rv": target_rv,
            "label_end_date": label_end_date,
        },
        index=rates_df.index,
    )


def build_forward_return_targets(
    prices_wide: pd.DataFrame,
    horizon: int = 5,
) -> tuple[pd.DataFrame, pd.Series]:
    """Build h-day forward ETF returns and label_end_date for portfolio optimization.

    Args:
        prices_wide: Wide DataFrame of adjusted close prices indexed by date.
        horizon: Forward return horizon in trading days.

    Returns:
        Tuple of (forward_returns_df, label_end_date_series).
    """
    fwd_returns = prices_wide.shift(-horizon) / prices_wide - 1.0
    label_end_date = pd.Series(prices_wide.index, index=prices_wide.index).shift(-horizon)
    return fwd_returns, label_end_date
