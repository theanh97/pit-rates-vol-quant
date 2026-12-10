"""Statistical forecast comparison tests: Diebold-Mariano (Newey-West + HLN) and Model Confidence Set."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class DMTestResult:
    """Result container for the Diebold-Mariano forecast accuracy comparison test."""

    statistic: float
    p_value_two_sided: float
    p_value_one_sided: float
    mean_loss_diff: float
    n_obs: int


@dataclass(frozen=True)
class MCSResult:
    """Result container for the Hansen-Lunde-Nason (2011) Model Confidence Set."""

    included_models: list[str]
    excluded_models: list[str]
    p_values: dict[str, float]
    alpha: float


def compute_loss(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    loss_type: str = "mse",
) -> np.ndarray:
    """Compute element-wise forecast loss vector (MSE, MAE, or QLIKE)."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    lt = loss_type.lower()

    if lt == "mse":
        return (yt - yp) ** 2
    if lt == "mae":
        return np.abs(yt - yp)
    if lt == "qlike":
        # QLIKE loss on variance (squared volatility): (sigma^2 / sigma_hat^2) - log(sigma^2 / sigma_hat^2) - 1
        var_true = np.clip(yt, 1e-6, None) ** 2
        var_pred = np.clip(yp, 1e-6, None) ** 2
        ratio = var_true / var_pred
        return ratio - np.log(ratio) - 1.0
    raise ValueError(f"Unsupported loss_type '{loss_type}'. Expected 'mse', 'mae', or 'qlike'.")


def pinball_loss(
    y_true: np.ndarray | pd.Series,
    y_pred_quantile: np.ndarray | pd.Series,
    quantile: float,
) -> float:
    """Compute mean pinball (check) loss for a given quantile level."""
    yt = np.asarray(y_true, dtype=float)
    yq = np.asarray(y_pred_quantile, dtype=float)
    err = yt - yq
    return float(np.mean(np.maximum(quantile * err, (quantile - 1.0) * err)))


def _newey_west_long_run_variance(d: np.ndarray, max_lag: int) -> float:
    """Compute Bartlett-kernel Newey-West HAC long-run variance estimator for series ``d``."""
    n = len(d)
    d_centered = d - np.mean(d)
    gamma_0 = float(np.dot(d_centered, d_centered) / n)
    lrv = gamma_0
    for lag in range(1, min(max_lag, n - 1) + 1):
        weight = 1.0 - lag / (max_lag + 1.0)
        gamma_k = float(np.dot(d_centered[lag:], d_centered[:-lag]) / n)
        lrv += 2.0 * weight * gamma_k
    return max(lrv, 1e-12)


def diebold_mariano_test(
    y_true: np.ndarray | pd.Series,
    y_pred_model: np.ndarray | pd.Series,
    y_pred_benchmark: np.ndarray | pd.Series,
    horizon: int = 5,
    loss_type: str = "mse",
) -> DMTestResult:
    """Run the Diebold-Mariano (1995) test with Newey-West HAC variance and HLN adjustment.

    Loss differential is defined as ``d_t = L(y_t, y_hat_model_t) - L(y_t, y_hat_bench_t)``.
    A negative DM statistic indicates that the candidate model achieves lower loss than the
    benchmark; ``p_value_one_sided`` tests ``H1: E[d_t] < 0`` (model beats benchmark).
    """
    loss_model = compute_loss(y_true, y_pred_model, loss_type=loss_type)
    loss_bench = compute_loss(y_true, y_pred_benchmark, loss_type=loss_type)
    d = loss_model - loss_bench
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 5:
        raise ValueError(f"At least 5 observations are required for DM test; got {n}.")

    d_bar = float(np.mean(d))
    max_lag = max(0, horizon - 1)
    lrv = _newey_west_long_run_variance(d, max_lag=max_lag)
    se = np.sqrt(lrv / n)

    if se <= 1e-12 or abs(d_bar) <= 1e-15:
        return DMTestResult(
            statistic=0.0,
            p_value_two_sided=1.0,
            p_value_one_sided=0.5,
            mean_loss_diff=d_bar,
            n_obs=n,
        )

    dm_raw = d_bar / se
    # Harvey, Leybourne & Newbold (1997) finite-sample modification
    h = max(1, horizon)
    hln_factor = np.sqrt(max((n + 1.0 - 2.0 * h + (h * (h - 1.0)) / n) / n, 1e-6))
    dm_stat = float(dm_raw * hln_factor)

    df = n - 1
    p_two = float(2.0 * stats.t.sf(abs(dm_stat), df=df))
    p_one = float(stats.t.cdf(dm_stat, df=df))

    return DMTestResult(
        statistic=dm_stat,
        p_value_two_sided=p_two,
        p_value_one_sided=p_one,
        mean_loss_diff=d_bar,
        n_obs=n,
    )


def _stationary_bootstrap_indices(
    n: int,
    block_length: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate Politis & Romano (1994) stationary block bootstrap indices of length ``n``."""
    p_restart = 1.0 / max(block_length, 1.0)
    indices = np.empty(n, dtype=int)
    indices[0] = int(rng.integers(0, n))
    for i in range(1, n):
        if rng.random() < p_restart:
            indices[i] = int(rng.integers(0, n))
        else:
            indices[i] = (indices[i - 1] + 1) % n
    return indices


def model_confidence_set(
    loss_df: pd.DataFrame,
    alpha: float = 0.05,
    n_bootstrap: int = 500,
    block_length: int = 10,
    seed: int = 42,
) -> MCSResult:
    """Compute the Hansen, Lunde & Nason (2011) Model Confidence Set (MCS).

    Uses the range statistic ``T_R`` and stationary block bootstrap to iteratively eliminate
    inferior models until the equal predictive ability null cannot be rejected at level ``alpha``.
    """
    clean_losses = loss_df.dropna()
    models = list(clean_losses.columns)
    n_obs = len(clean_losses)
    if len(models) == 0:
        raise ValueError("loss_df must contain at least one model column.")
    if len(models) == 1:
        return MCSResult(
            included_models=models,
            excluded_models=[],
            p_values={models[0]: 1.0},
            alpha=alpha,
        )

    rng = np.random.default_rng(seed)
    boot_indices = np.array(
        [
            _stationary_bootstrap_indices(n_obs, block_length=float(block_length), rng=rng)
            for _ in range(n_bootstrap)
        ],
        dtype=int,
    )

    surviving = list(models)
    excluded: list[str] = []
    mcs_pvals: dict[str, float] = {}
    running_max_p = 0.0

    loss_matrix_full = clean_losses.to_numpy(dtype=float)
    col_to_idx = {m: idx for idx, m in enumerate(models)}

    while len(surviving) > 1:
        idxs = [col_to_idx[m] for m in surviving]
        L = loss_matrix_full[:, idxs]  # (T, M)
        m_count = L.shape[1]

        # Average loss of each model relative to the cross-sectional average of surviving models
        d_i = L - L.mean(axis=1, keepdims=True)  # (T, M)
        d_bar = d_i.mean(axis=0)  # (M,)

        # Bootstrap distribution of centered relative losses
        boot_means = np.empty((n_bootstrap, m_count), dtype=float)
        for b in range(n_bootstrap):
            boot_means[b] = d_i[boot_indices[b]].mean(axis=0) - d_bar

        var_boot = np.var(boot_means, axis=0, ddof=1)
        se_boot = np.sqrt(np.clip(var_boot, 1e-12, None))

        t_stats = d_bar / se_boot
        t_max_obs = float(np.max(t_stats))
        t_max_boot = np.max(boot_means / se_boot[None, :], axis=1)

        p_val = float(np.mean(t_max_boot >= t_max_obs))
        running_max_p = max(running_max_p, p_val)

        worst_pos = int(np.argmax(t_stats))
        worst_model = surviving[worst_pos]
        mcs_pvals[worst_model] = running_max_p

        if running_max_p < alpha:
            excluded.append(worst_model)
            surviving.pop(worst_pos)
        else:
            # Remaining models all belong to the Superior Set of Models
            for m in surviving:
                mcs_pvals.setdefault(m, running_max_p)
            break

    if len(surviving) == 1:
        mcs_pvals[surviving[0]] = 1.0

    return MCSResult(
        included_models=surviving,
        excluded_models=excluded,
        p_values=mcs_pvals,
        alpha=alpha,
    )


def evaluate_forecast_table(
    oos_df: pd.DataFrame,
    benchmark_col: str = "har_rv",
    horizon: int = 5,
    loss_type: str = "qlike",
    mcs_alpha: float = 0.05,
    mcs_n_bootstrap: int = 500,
    seed: int = 42,
) -> pd.DataFrame:
    """Summarize OOS accuracy, DM tests vs. fixed benchmark, and MCS membership."""
    y_true = oos_df["y_true"]
    model_cols = [c for c in oos_df.columns if c != "y_true"]
    if benchmark_col not in model_cols:
        benchmark_col = model_cols[0]

    loss_df = pd.DataFrame(
        {m: compute_loss(y_true, oos_df[m], loss_type=loss_type) for m in model_cols},
        index=oos_df.index,
    )
    mcs = model_confidence_set(
        loss_df,
        alpha=mcs_alpha,
        n_bootstrap=mcs_n_bootstrap,
        seed=seed,
    )

    rows: list[dict[str, object]] = []
    for m in model_cols:
        mse = float(np.mean(compute_loss(y_true, oos_df[m], loss_type="mse")))
        mae = float(np.mean(compute_loss(y_true, oos_df[m], loss_type="mae")))
        qlike = float(np.mean(compute_loss(y_true, oos_df[m], loss_type="qlike")))
        if m == benchmark_col:
            dm_stat, dm_p_two, dm_p_one = 0.0, 1.0, 0.5
        else:
            dm = diebold_mariano_test(
                y_true=y_true,
                y_pred_model=oos_df[m],
                y_pred_benchmark=oos_df[benchmark_col],
                horizon=horizon,
                loss_type=loss_type,
            )
            dm_stat = dm.statistic
            dm_p_two = dm.p_value_two_sided
            dm_p_one = dm.p_value_one_sided

        rows.append(
            {
                "model": m,
                "mse": mse,
                "mae": mae,
                "qlike": qlike,
                "dm_stat_vs_bench": dm_stat,
                "dm_pval_two_sided": dm_p_two,
                "dm_pval_one_sided": dm_p_one,
                "mcs_pval": mcs.p_values.get(m, 1.0),
                "in_mcs": m in mcs.included_models,
            }
        )

    return pd.DataFrame(rows).set_index("model")
