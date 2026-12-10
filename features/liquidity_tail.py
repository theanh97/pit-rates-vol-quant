"""Liquidity (Amihud Illiquidity, Rolling ADV) and cross-asset tail-risk features."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_liquidity_and_tail_features(
    etfs_long: pd.DataFrame,
    vol_indices_wide: pd.DataFrame,
    calendar_index: pd.DatetimeIndex,
    amihud_window: int = 20,
    adv_window: int = 20,
    vol_zscore_window: int = 63,
    rates_rv_22d: pd.Series | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute Amihud illiquidity, rolling ADV, and implied tail-risk ratios.

    Args:
        etfs_long: Long-format ETF DataFrame with [date, ticker, close, adj_close, volume].
        vol_indices_wide: Wide DataFrame with columns such as VIX, MOVE, SKEW.
        calendar_index: Canonical trading date index.
        amihud_window: Rolling window for Amihud illiquidity averaging.
        adv_window: Rolling window for Average Daily Dollar Volume (ADV).
        vol_zscore_window: Rolling window for volatility index Z-scores.
        rates_rv_22d: Optional 22-day rate realized volatility fallback when MOVE is missing.

    Returns:
        Tuple of (features_df, adv_dollar_wide_df).
    """
    features = pd.DataFrame(index=calendar_index)

    close_wide = (
        etfs_long.pivot(index="date", columns="ticker", values="close")
        .sort_index()
        .reindex(calendar_index)
        .ffill()
    )
    adj_wide = (
        etfs_long.pivot(index="date", columns="ticker", values="adj_close")
        .sort_index()
        .reindex(calendar_index)
        .ffill()
    )
    vol_wide = (
        etfs_long.pivot(index="date", columns="ticker", values="volume")
        .sort_index()
        .reindex(calendar_index)
        .fillna(0.0)
    )

    ret_wide = adj_wide.pct_change(1)
    dollar_vol = close_wide * vol_wide
    adv_dollar = dollar_vol.rolling(window=adv_window, min_periods=max(5, adv_window // 2)).mean()

    # Amihud Illiquidity: |R_t| / DollarVolume_t (scaled by 1e9 for numerical conditioning)
    amihud_raw = (ret_wide.abs() / dollar_vol.replace(0.0, np.nan)) * 1e9
    amihud_rolling = amihud_raw.rolling(
        window=amihud_window, min_periods=max(5, amihud_window // 2)
    ).mean()

    for ticker in amihud_rolling.columns:
        features[f"amihud_{ticker}"] = amihud_rolling[ticker]
        features[f"log_adv_{ticker}"] = np.log(adv_dollar[ticker].clip(lower=1.0))

    features["amihud_rates_avg"] = amihud_rolling[
        [c for c in ["SHY", "IEF", "TLT"] if c in amihud_rolling.columns]
    ].mean(axis=1)

    # Volatility & tail-risk indices
    vol_aligned = (
        vol_indices_wide.reindex(calendar_index).ffill()
        if not vol_indices_wide.empty
        else pd.DataFrame(index=calendar_index)
    )

    vix = vol_aligned["VIX"] if "VIX" in vol_aligned.columns else pd.Series(np.nan, index=calendar_index)
    skew = vol_aligned["SKEW"] if "SKEW" in vol_aligned.columns else pd.Series(np.nan, index=calendar_index)
    if "MOVE" in vol_aligned.columns and vol_aligned["MOVE"].notna().any():
        move = vol_aligned["MOVE"]
    elif rates_rv_22d is not None:
        move = rates_rv_22d.reindex(calendar_index)
    else:
        move = pd.Series(np.nan, index=calendar_index)

    features["VIX"] = vix
    features["MOVE"] = move
    features["SKEW"] = skew
    features["skew_vix_ratio"] = skew / vix.replace(0.0, np.nan)
    features["move_vix_ratio"] = move / vix.replace(0.0, np.nan)

    for col in ["VIX", "MOVE", "skew_vix_ratio"]:
        rolling_mean = features[col].rolling(
            window=vol_zscore_window, min_periods=max(10, vol_zscore_window // 3)
        ).mean()
        rolling_std = features[col].rolling(
            window=vol_zscore_window, min_periods=max(10, vol_zscore_window // 3)
        ).std()
        features[f"{col}_zscore"] = (features[col] - rolling_mean) / rolling_std.replace(0.0, np.nan)

    return features, adv_dollar
