"""Net-of-cost portfolio backtest engine with execution lag and regime attribution."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from backtest.market_impact import SquareRootMarketImpactModel
from backtest.optimizer import MeanCVaROptimizer, build_vol_scaled_scenarios


@dataclass
class BacktestResult:
    """Full net-of-cost backtest output including equity curves, weights, costs, and metrics."""

    daily_ledger: pd.DataFrame
    weights_history: pd.DataFrame
    summary_metrics: dict[str, float]


def compute_performance_metrics(
    returns: pd.Series,
    annualization_factor: int = 252,
) -> dict[str, float]:
    """Compute institutional risk-adjusted performance statistics for a daily return series."""
    r = returns.dropna().astype(float)
    if len(r) < 2:
        return {
            "cagr": 0.0,
            "ann_vol": 0.0,
            "sharpe": 0.0,
            "sortino": 0.0,
            "max_drawdown": 0.0,
            "calmar": 0.0,
            "cvar_95_daily": 0.0,
        }

    cum = (1.0 + r).cumprod()
    total_years = len(r) / float(annualization_factor)
    cagr = float(cum.iloc[-1] ** (1.0 / max(total_years, 1e-6)) - 1.0)
    ann_vol = float(r.std(ddof=1) * np.sqrt(annualization_factor))
    sharpe = float((r.mean() * annualization_factor) / ann_vol) if ann_vol > 1e-12 else 0.0

    downside = r[r < 0.0]
    downside_vol = float(downside.std(ddof=1) * np.sqrt(annualization_factor)) if len(downside) > 1 else 0.0
    sortino = float((r.mean() * annualization_factor) / downside_vol) if downside_vol > 1e-12 else 0.0

    running_max = cum.cummax()
    drawdown = cum / running_max - 1.0
    max_dd = float(drawdown.min())
    calmar = float(cagr / abs(max_dd)) if abs(max_dd) > 1e-12 else 0.0

    q05 = float(r.quantile(0.05))
    tail = r[r <= q05]
    cvar_95 = float(-tail.mean()) if len(tail) > 0 else float(-q05)

    return {
        "cagr": cagr,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": max_dd,
        "calmar": calmar,
        "cvar_95_daily": cvar_95,
    }


class NetOfCostBacktestEngine:
    """Chronological backtest engine enforcing execution lag and square-root market impact."""

    def __init__(
        self,
        optimizer: MeanCVaROptimizer,
        impact_model: SquareRootMarketImpactModel,
        initial_aum: float = 100_000_000.0,
        rebalance_frequency: str = "W-FRI",
        scenario_window_days: int = 126,
        annualization_factor: int = 252,
    ) -> None:
        self.optimizer = optimizer
        self.impact_model = impact_model
        self.initial_aum = initial_aum
        self.rebalance_frequency = rebalance_frequency
        self.scenario_window_days = scenario_window_days
        self.annualization_factor = annualization_factor

    def _select_rebalance_dates(self, dates: pd.DatetimeIndex) -> set[pd.Timestamp]:
        if self.rebalance_frequency.upper() == "D":
            return set(dates)
        s = pd.Series(dates, index=dates)
        rebal = s.resample(self.rebalance_frequency).last().dropna()
        return set(pd.DatetimeIndex(rebal.values))

    def run(
        self,
        etf_returns: pd.DataFrame,
        adv_dollar: pd.DataFrame,
        predicted_rate_vol: pd.Series,
        realized_rate_vol_22d: pd.Series,
        assets: list[str] | None = None,
    ) -> BacktestResult:
        """Simulate portfolio construction and net-of-cost execution over the backtest period.

        At rebalance date ``t``, only returns strictly up to ``t`` and forecasts known at ``t``
        are used to determine weights ``w_t``, which are executed with a 1-day lag so that
        ``w_t`` earns returns starting on ``t+1``.
        """
        universe = assets or list(etf_returns.columns)
        rets = etf_returns[universe].dropna()
        adv = adv_dollar[universe].reindex(rets.index).ffill()
        daily_vol = rets.rolling(window=22, min_periods=10).std().bfill()

        # Strictly causal daily vol: use rolling window; drop initial warm-up rows
        valid_start = max(self.scenario_window_days, 22)
        if len(rets) <= valid_start + 5:
            raise ValueError("Insufficient return history for backtest scenario_window_days.")

        sim_dates = rets.index[valid_start:]
        rebal_dates = self._select_rebalance_dates(sim_dates)

        n_assets = len(universe)
        current_weights = pd.Series(1.0 / n_assets, index=universe, dtype=float)
        pending_weights: pd.Series | None = None

        gross_nav = self.initial_aum
        net_nav = self.initial_aum

        ledger_rows: list[dict[str, float | pd.Timestamp]] = []
        weight_rows: list[pd.Series] = []

        for dt in sim_dates:
            day_ret_vec = rets.loc[dt]

            # Apply trade scheduled from previous close (strict 1-day execution lag)
            cost_pct = 0.0
            spread_usd = 0.0
            impact_usd = 0.0
            turnover = 0.0
            if pending_weights is not None:
                cost_info = self.impact_model.compute_rebalance_cost(
                    prev_weights=current_weights,
                    target_weights=pending_weights,
                    aum=net_nav,
                    daily_volatility=daily_vol.loc[dt],
                    adv_dollar=adv.loc[dt],
                )
                cost_pct = cost_info.total_cost_pct
                spread_usd = cost_info.spread_cost_usd
                impact_usd = cost_info.impact_cost_usd
                turnover = cost_info.turnover
                current_weights = pending_weights.copy()
                pending_weights = None

            gross_ret = float((current_weights * day_ret_vec).sum())
            net_ret = gross_ret - cost_pct

            gross_nav *= 1.0 + gross_ret
            net_nav *= 1.0 + net_ret

            # Drift weights after daily returns
            grown = current_weights * (1.0 + day_ret_vec)
            grown_sum = float(grown.sum())
            if grown_sum > 0:
                current_weights = grown / grown_sum

            ledger_rows.append(
                {
                    "date": dt,
                    "gross_return": gross_ret,
                    "net_return": net_ret,
                    "gross_nav": gross_nav,
                    "net_nav": net_nav,
                    "cost_pct": cost_pct,
                    "spread_cost_usd": spread_usd,
                    "impact_cost_usd": impact_usd,
                    "turnover": turnover,
                }
            )
            weight_rows.append(current_weights.rename(dt))

            # Schedule next rebalance at close of date t (executed at t+1)
            if dt in rebal_dates:
                loc_pos = int(rets.index.get_loc(dt))
                hist_window = rets.iloc[max(0, loc_pos - self.scenario_window_days + 1) : loc_pos + 1]

                # Causal expected return proxy: exponentially weighted momentum/carry shrunk toward 0
                ewm_mu = hist_window.ewm(span=63, min_periods=20).mean().iloc[-1] * 0.5

                # Scale scenarios by predicted rate volatility ratio (Filtered Historical Simulation)
                pred_v = predicted_rate_vol.get(dt, np.nan)
                real_v = realized_rate_vol_22d.get(dt, np.nan)
                vol_ratio = (
                    float(pred_v / real_v)
                    if np.isfinite(pred_v) and np.isfinite(real_v) and real_v > 1e-6
                    else 1.0
                )
                scenarios = build_vol_scaled_scenarios(hist_window, vol_scale_factor=vol_ratio)
                opt_res = self.optimizer.optimize(
                    expected_returns=ewm_mu,
                    return_scenarios=scenarios,
                    prev_weights=current_weights,
                )
                pending_weights = opt_res.weights

        ledger = pd.DataFrame(ledger_rows).set_index("date")
        weights_df = pd.DataFrame(weight_rows)

        gross_metrics = compute_performance_metrics(
            ledger["gross_return"], annualization_factor=self.annualization_factor
        )
        net_metrics = compute_performance_metrics(
            ledger["net_return"], annualization_factor=self.annualization_factor
        )

        years = len(ledger) / float(self.annualization_factor)
        ann_turnover = float(ledger["turnover"].sum() / max(years, 1e-6))
        cost_drag_bps = float((gross_metrics["cagr"] - net_metrics["cagr"]) * 10_000.0)

        summary = {
            "gross_cagr": gross_metrics["cagr"],
            "net_cagr": net_metrics["cagr"],
            "gross_sharpe": gross_metrics["sharpe"],
            "net_sharpe": net_metrics["sharpe"],
            "net_sortino": net_metrics["sortino"],
            "net_ann_vol": net_metrics["ann_vol"],
            "net_max_drawdown": net_metrics["max_drawdown"],
            "net_calmar": net_metrics["calmar"],
            "net_cvar_95_daily": net_metrics["cvar_95_daily"],
            "annual_turnover": ann_turnover,
            "cost_drag_bps_per_year": cost_drag_bps,
        }

        return BacktestResult(
            daily_ledger=ledger,
            weights_history=weights_df,
            summary_metrics=summary,
        )


def classify_macro_regimes(
    rates_df: pd.DataFrame,
    vol_series: pd.Series,
) -> pd.Series:
    """Classify each trading day into Rate Hiking, Rate Cutting, or Vol/Liquidity Crisis regimes."""
    aligned_vol = vol_series.reindex(rates_df.index).ffill()
    vol_threshold = float(aligned_vol.quantile(0.85))
    dgs2_chg_63d = rates_df["DGS2"].diff(63) if "DGS2" in rates_df.columns else rates_df.iloc[:, 0].diff(63)

    regimes = pd.Series("Neutral / Range-Bound", index=rates_df.index, dtype=object)
    regimes.loc[dgs2_chg_63d > 0.25] = "Rate Hiking Cycle"
    regimes.loc[dgs2_chg_63d < -0.25] = "Rate Cutting Cycle"
    regimes.loc[aligned_vol >= vol_threshold] = "Liquidity / Vol Crisis"
    return regimes
