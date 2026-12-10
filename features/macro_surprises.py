"""Point-in-time macroeconomic surprise and release-decay feature extraction."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_macro_surprise_features(
    macro_pit_df: pd.DataFrame,
    series_ids: list[str] | None = None,
    zscore_window: int = 24,
    decay_halflife_days: float = 10.0,
) -> pd.DataFrame:
    """Compute strictly causal macroeconomic surprise indicators from PIT-aligned data.

    A surprise is triggered whenever a new release date appears in the PIT series:
    ``raw_change = actual_t - prior_release_value``, compared against the causal rolling
    median of prior release changes, and standardized by the causal rolling standard deviation.

    Args:
        macro_pit_df: Output from ``PITDatabase.get_pit_macro_panel`` indexed by trading_date.
        series_ids: Macro series names to process (e.g., ['PAYEMS', 'CPIAUCSL', 'DFF']).
        zscore_window: Number of prior release events used for rolling median/std baseline.
        decay_halflife_days: Half-life in calendar days for release freshness weight.

    Returns:
        DataFrame indexed by trading_date with surprise Z-scores and freshness weights.
    """
    if series_ids is None:
        series_ids = [
            col
            for col in macro_pit_df.columns
            if not col.endswith("_obs_date") and not col.endswith("_release_date")
        ]

    features = pd.DataFrame(index=macro_pit_df.index)
    min_events = max(3, min(6, zscore_window // 4))

    for sid in series_ids:
        if sid not in macro_pit_df.columns:
            continue

        values = macro_pit_df[sid].astype(float)
        rel_col = f"{sid}_release_date"
        rel_dates = (
            pd.to_datetime(macro_pit_df[rel_col])
            if rel_col in macro_pit_df.columns
            else pd.Series(pd.NaT, index=macro_pit_df.index)
        )

        # Detect strictly causal release events (when release_date advances)
        is_new_release = rel_dates.notna() & (rel_dates != rel_dates.shift(1))
        release_vals = values.loc[is_new_release]

        if len(release_vals) >= 2:
            if sid == "CPIAUCSL":
                release_chg = release_vals.pct_change(1) * 100.0
            else:
                release_chg = release_vals.diff(1)

            # Strictly causal expectation: rolling median of PRIOR releases (shifted by 1)
            prior_median = (
                release_chg.shift(1)
                .rolling(window=zscore_window, min_periods=min_events)
                .median()
            )
            prior_std = (
                release_chg.shift(1)
                .rolling(window=zscore_window, min_periods=min_events)
                .std()
            )
            raw_surprise = release_chg - prior_median
            surprise_z = raw_surprise / prior_std.replace(0.0, np.nan)
            surprise_z = surprise_z.clip(-5.0, 5.0)

            features[f"{sid}_chg"] = release_chg.reindex(macro_pit_df.index).ffill()
            features[f"{sid}_surprise_z"] = surprise_z.reindex(macro_pit_df.index).ffill()
        else:
            features[f"{sid}_chg"] = 0.0
            features[f"{sid}_surprise_z"] = 0.0

        # Calendar days since latest known release (strictly >= 0)
        days_since = (macro_pit_df.index.to_series() - rel_dates).dt.days.clip(lower=0)
        decay_weight = np.exp(-np.log(2.0) * days_since / decay_halflife_days)
        features[f"{sid}_days_since_release"] = days_since
        features[f"{sid}_surprise_decayed"] = (
            features[f"{sid}_surprise_z"].fillna(0.0) * decay_weight.fillna(0.0)
        )

    return features
