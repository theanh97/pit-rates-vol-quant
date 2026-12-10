"""CVXPY Mean-CVaR portfolio optimizer with L1 turnover penalty and volatility targeting."""

from __future__ import annotations

from dataclasses import dataclass

import cvxpy as cp
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class OptimizationResult:
    """Output of a single rebalance Mean-CVaR optimization step."""

    weights: pd.Series
    expected_return: float
    cvar: float
    turnover: float
    status: str


class MeanCVaROptimizer:
    """Convex Mean-CVaR portfolio optimizer using the Rockafellar-Uryasev formulation.

    Solves at each rebalance date:
        maximize   w^T mu - lambda_risk * CVaR_alpha(w) - lambda_tc * ||w - w_prev||_1
        subject to sum(w) == 1, min_weight <= w <= max_weight
    with optional ex-ante annualized volatility targeting into a cash proxy (e.g., SHY).
    """

    def __init__(
        self,
        cvar_alpha: float = 0.95,
        lambda_risk: float = 2.0,
        lambda_tc: float = 0.0015,
        min_weight: float = 0.0,
        max_weight: float = 0.60,
        target_vol_annual: float | None = 0.10,
        cash_proxy: str = "SHY",
        solver: str = "CLARABEL",
    ) -> None:
        self.cvar_alpha = cvar_alpha
        self.lambda_risk = lambda_risk
        self.lambda_tc = lambda_tc
        self.min_weight = min_weight
        self.max_weight = max_weight
        self.target_vol_annual = target_vol_annual
        self.cash_proxy = cash_proxy
        self.solver = solver

    def optimize(
        self,
        expected_returns: pd.Series,
        return_scenarios: pd.DataFrame,
        prev_weights: pd.Series | None = None,
    ) -> OptimizationResult:
        """Compute optimal target portfolio weights for the given asset universe."""
        assets = list(expected_returns.index)
        n_assets = len(assets)
        mu = expected_returns.to_numpy(dtype=float)
        R = return_scenarios[assets].dropna().to_numpy(dtype=float)
        n_scenarios = R.shape[0]

        if n_scenarios < 10:
            eq = pd.Series(1.0 / n_assets, index=assets, dtype=float)
            return OptimizationResult(
                weights=eq,
                expected_return=float(eq.to_numpy() @ mu),
                cvar=0.0,
                turnover=0.0 if prev_weights is None else float(np.abs(eq - prev_weights.reindex(assets).fillna(0.0)).sum()),
                status="insufficient_scenarios_equal_weight",
            )

        w_prev = (
            prev_weights.reindex(assets).fillna(0.0).to_numpy(dtype=float)
            if prev_weights is not None
            else np.full(n_assets, 1.0 / n_assets, dtype=float)
        )

        w = cp.Variable(n_assets)
        zeta = cp.Variable()
        u = cp.Variable(n_scenarios, nonneg=True)

        portfolio_losses = -(R @ w)
        cvar_expr = zeta + (1.0 / ((1.0 - self.cvar_alpha) * n_scenarios)) * cp.sum(u)
        turnover_expr = cp.norm1(w - w_prev)

        objective = cp.Maximize(
            mu @ w - self.lambda_risk * cvar_expr - self.lambda_tc * turnover_expr
        )
        constraints = [
            cp.sum(w) == 1.0,
            w >= self.min_weight,
            w <= self.max_weight,
            u >= portfolio_losses - zeta,
        ]
        problem = cp.Problem(objective, constraints)

        status = "failed"
        for solver_name in [self.solver, "CLARABEL", "ECOS", "SCS"]:
            try:
                problem.solve(solver=solver_name)
                if problem.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) and w.value is not None:
                    status = str(problem.status)
                    break
            except Exception:
                continue

        if w.value is None:
            w_opt = w_prev.copy()
            status = "fallback_prev_weights"
        else:
            w_opt = np.clip(np.asarray(w.value, dtype=float), self.min_weight, self.max_weight)
            w_sum = float(np.sum(w_opt))
            w_opt = w_opt / w_sum if w_sum > 0 else np.full(n_assets, 1.0 / n_assets)

        weights_series = pd.Series(w_opt, index=assets, dtype=float)

        # Optional ex-ante volatility targeting: deleverage into cash_proxy when vol exceeds target
        if self.target_vol_annual is not None and self.cash_proxy in weights_series.index:
            scen_port_ret = R @ weights_series.to_numpy(dtype=float)
            est_ann_vol = float(np.std(scen_port_ret, ddof=1) * np.sqrt(252.0))
            if est_ann_vol > self.target_vol_annual and est_ann_vol > 1e-8:
                scale = self.target_vol_annual / est_ann_vol
                scaled = weights_series * scale
                scaled[self.cash_proxy] += 1.0 - float(scaled.sum())
                scaled = scaled.clip(lower=self.min_weight, upper=self.max_weight)
                scaled = scaled / float(scaled.sum())
                weights_series = scaled

        final_w = weights_series.to_numpy(dtype=float)
        port_losses_final = -(R @ final_w)
        var_level = float(np.quantile(port_losses_final, self.cvar_alpha))
        tail_losses = port_losses_final[port_losses_final >= var_level]
        final_cvar = float(np.mean(tail_losses)) if len(tail_losses) > 0 else var_level

        return OptimizationResult(
            weights=weights_series,
            expected_return=float(final_w @ mu),
            cvar=final_cvar,
            turnover=float(np.sum(np.abs(final_w - w_prev))),
            status=status,
        )


def build_vol_scaled_scenarios(
    historical_returns: pd.DataFrame,
    vol_scale_factor: float = 1.0,
) -> pd.DataFrame:
    """Apply Filtered Historical Simulation scaling to return scenarios using forecast vol ratio."""
    clipped_scale = float(np.clip(vol_scale_factor, 0.5, 2.5))
    return historical_returns * clipped_scale
