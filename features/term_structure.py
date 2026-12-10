"""Dynamic Nelson-Siegel term-structure factor extraction for US Treasury yields."""

from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_MATURITIES: dict[str, float] = {
    "DGS2": 2.0,
    "DGS5": 5.0,
    "DGS10": 10.0,
    "DGS30": 30.0,
}


def nelson_siegel_loadings(maturities: np.ndarray, decay_lambda: float = 0.0609) -> np.ndarray:
    """Compute the (N_maturities, 3) Nelson-Siegel factor loading matrix.

    Args:
        maturities: Array of bond maturities in years (e.g., [2, 5, 10, 30]).
        decay_lambda: Decay parameter controlling the curvature peak location.

    Returns:
        Design matrix X with columns [1, slope_loading, curvature_loading].
    """
    tau = np.asarray(maturities, dtype=float)
    x = decay_lambda * tau
    slope_loading = (1.0 - np.exp(-x)) / x
    curvature_loading = slope_loading - np.exp(-x)
    level_loading = np.ones_like(tau)
    return np.column_stack([level_loading, slope_loading, curvature_loading])


def extract_nelson_siegel_factors(
    rates_df: pd.DataFrame,
    maturities_map: dict[str, float] | None = None,
    decay_lambda: float = 0.0609,
) -> pd.DataFrame:
    """Extract daily Nelson-Siegel Level, Slope, and Curvature factors via cross-sectional OLS.

    Each trading day is estimated independently using only that day's yield curve,
    guaranteeing strictly causal (zero look-ahead) factor extraction.

    Args:
        rates_df: Wide DataFrame indexed by date with yield columns (e.g., DGS2, DGS5, DGS10, DGS30).
        maturities_map: Mapping from column name to maturity in years.
        decay_lambda: Nelson-Siegel decay parameter.

    Returns:
        DataFrame indexed by date containing ns_level, ns_slope, ns_curvature, ns_rmse,
        curve spreads (spread_2s10s, spread_5s30s), and 1-day/5-day factor changes.
    """
    mat_map = maturities_map or DEFAULT_MATURITIES
    available_cols = [col for col in mat_map if col in rates_df.columns]
    if len(available_cols) < 3:
        raise ValueError(
            f"At least 3 yield maturities are required for Nelson-Siegel decomposition; got {available_cols}."
        )

    taus = np.array([mat_map[c] for c in available_cols], dtype=float)
    design = nelson_siegel_loadings(taus, decay_lambda=decay_lambda)
    pinv_design = np.linalg.pinv(design)

    yields_mat = rates_df[available_cols].to_numpy(dtype=float)
    betas = yields_mat @ pinv_design.T
    fitted = betas @ design.T
    rmse = np.sqrt(np.mean((yields_mat - fitted) ** 2, axis=1))

    factors = pd.DataFrame(
        {
            "ns_level": betas[:, 0],
            "ns_slope": betas[:, 1],
            "ns_curvature": betas[:, 2],
            "ns_rmse": rmse,
        },
        index=rates_df.index,
    )

    if {"DGS10", "DGS2"}.issubset(rates_df.columns):
        factors["spread_2s10s"] = rates_df["DGS10"] - rates_df["DGS2"]
    if {"DGS30", "DGS5"}.issubset(rates_df.columns):
        factors["spread_5s30s"] = rates_df["DGS30"] - rates_df["DGS5"]

    for col in ["ns_level", "ns_slope", "ns_curvature"]:
        factors[f"{col}_chg_1d"] = factors[col].diff(1)
        factors[f"{col}_chg_5d"] = factors[col].diff(5)

    return factors
