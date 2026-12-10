"""Unified strictly causal feature engineering pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from features.liquidity_tail import compute_liquidity_and_tail_features
from features.macro_surprises import compute_macro_surprise_features
from features.term_structure import extract_nelson_siegel_factors
from features.volatility import (
    build_forward_return_targets,
    build_forward_volatility_target,
    compute_etf_return_and_vol_features,
    compute_har_volatility_features,
)


@dataclass
class FeaturePipelineOutput:
    """Structured output of the econometric feature pipeline."""

    features: pd.DataFrame
    target_rv: pd.Series
    label_end_dates: pd.Series
    etf_prices: pd.DataFrame
    etf_returns: pd.DataFrame
    etf_vol: pd.DataFrame
    etf_fwd_returns: pd.DataFrame
    adv_dollar: pd.DataFrame


def build_feature_pipeline(
    pit_dataset: dict[str, pd.DataFrame],
    model_config: dict[str, Any] | None = None,
) -> FeaturePipelineOutput:
    """Run all econometric feature extractors on a PIT-aligned dataset.

    Strictly avoids any backward-filling or future-referencing operations so that
    every feature row at date ``t`` depends exclusively on data with ``date <= t``
    and ``realtime_start <= t``.
    """
    cfg = (model_config or {}).get("features", {})
    ns_lambda = float(cfg.get("nelson_siegel_lambda", 0.0609))
    rv_windows = tuple(cfg.get("rv_windows", [1, 5, 22]))
    amihud_window = int(cfg.get("amihud_window", 20))
    adv_window = int(cfg.get("adv_window", 20))
    surprise_window = int(cfg.get("surprise_zscore_window", 24))
    vol_zscore_window = int(cfg.get("vol_zscore_window", 63))
    horizon = int(cfg.get("forecast_horizon_days", 5))
    primary_series = str(cfg.get("primary_rate_series", "DGS10"))

    rates_df = pit_dataset["rates"]
    etfs_long = pit_dataset["etfs"]
    vol_df = pit_dataset["vol_indices"]
    macro_pit = pit_dataset["macro_pit"]
    calendar_index = pd.DatetimeIndex(pit_dataset["calendar"].index)

    ns_features = extract_nelson_siegel_factors(rates_df, decay_lambda=ns_lambda)
    har_features = compute_har_volatility_features(
        rates_df,
        primary_series=primary_series,
        windows=(int(rv_windows[0]), int(rv_windows[1]), int(rv_windows[2])),
    )
    macro_features = compute_macro_surprise_features(
        macro_pit,
        zscore_window=surprise_window,
    )
    liq_tail_features, adv_dollar = compute_liquidity_and_tail_features(
        etfs_long=etfs_long,
        vol_indices_wide=vol_df,
        calendar_index=calendar_index,
        amihud_window=amihud_window,
        adv_window=adv_window,
        vol_zscore_window=vol_zscore_window,
        rates_rv_22d=har_features["rv_22d"],
    )

    etf_prices, etf_returns, etf_vol = compute_etf_return_and_vol_features(
        etfs_long=etfs_long,
        calendar_index=calendar_index,
        vol_window=int(rv_windows[2]),
    )
    etf_fwd_returns, _ = build_forward_return_targets(etf_prices, horizon=horizon)

    target_df = build_forward_volatility_target(
        rates_df=rates_df,
        primary_series=primary_series,
        horizon=horizon,
    )

    combined = pd.concat(
        [ns_features, har_features, macro_features, liq_tail_features],
        axis=1,
    ).reindex(calendar_index)

    # Strictly causal imputation for initial warm-up / missing macro surprise values:
    # forward-fill only, never backfill, then fill remaining leading NaNs with 0.0 for surprise terms.
    surprise_cols = [c for c in combined.columns if "surprise" in c or "days_since" in c]
    if surprise_cols:
        combined[surprise_cols] = combined[surprise_cols].ffill().fillna(0.0)

    return FeaturePipelineOutput(
        features=combined,
        target_rv=target_df["target_rv"].reindex(calendar_index),
        label_end_dates=target_df["label_end_date"].reindex(calendar_index),
        etf_prices=etf_prices,
        etf_returns=etf_returns,
        etf_vol=etf_vol,
        etf_fwd_returns=etf_fwd_returns,
        adv_dollar=adv_dollar,
    )
