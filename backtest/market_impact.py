"""Non-linear Square-Root Market Impact and Bid-Ask Spread execution cost model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ExecutionCostBreakdown:
    """Itemized execution cost report for a single portfolio rebalance."""

    total_cost_usd: float
    total_cost_pct: float
    spread_cost_usd: float
    impact_cost_usd: float
    turnover: float
    max_participation_rate: float
    per_asset_cost_usd: pd.Series
    per_asset_participation: pd.Series


class SquareRootMarketImpactModel:
    """Institutional execution cost model combining Bid-Ask Spread and Square-Root Market Impact.

    For each asset ``i`` traded at rebalance date ``t`` with notional trade size
    ``|Delta Q_{i,t}| = |Delta w_{i,t}| * AUM_t``:

        SpreadCost_{i,t} = (0.5 * Spread_{i,t}) * |Delta Q_{i,t}|
        ImpactCost_{i,t} = Y * sigma_{i,t} * sqrt(|Delta Q_{i,t}| / ADV_{i,t}) * |Delta Q_{i,t}|
    """

    def __init__(
        self,
        impact_coeff_y: float = 0.5,
        half_spread_bps: dict[str, float] | None = None,
        default_half_spread_bps: float = 1.0,
        max_participation_rate: float = 0.05,
    ) -> None:
        self.impact_coeff_y = impact_coeff_y
        self.half_spread_bps = half_spread_bps or {
            "SHY": 0.5,
            "IEF": 1.0,
            "TLT": 1.5,
            "SPY": 0.5,
        }
        self.default_half_spread_bps = default_half_spread_bps
        self.max_participation_rate = max_participation_rate

    def compute_rebalance_cost(
        self,
        prev_weights: pd.Series,
        target_weights: pd.Series,
        aum: float,
        daily_volatility: pd.Series,
        adv_dollar: pd.Series,
    ) -> ExecutionCostBreakdown:
        """Calculate dollar and percentage execution costs for a portfolio rebalance.

        Args:
            prev_weights: Pre-trade portfolio weights indexed by asset ticker.
            target_weights: Desired post-trade portfolio weights indexed by asset ticker.
            aum: Current portfolio net asset value in USD.
            daily_volatility: Daily return volatility (not annualized) per asset.
            adv_dollar: Rolling Average Daily Dollar Volume (ADV in USD) per asset.

        Returns:
            ``ExecutionCostBreakdown`` with spread, impact, and participation metrics.
        """
        assets = list(target_weights.index)
        w_prev = prev_weights.reindex(assets).fillna(0.0).astype(float)
        w_new = target_weights.reindex(assets).fillna(0.0).astype(float)
        delta_w = (w_new - w_prev).abs()

        trade_notional = delta_w * float(aum)
        turnover = float(delta_w.sum())

        spread_costs: dict[str, float] = {}
        impact_costs: dict[str, float] = {}
        participations: dict[str, float] = {}

        for asset in assets:
            dq = float(trade_notional[asset])
            if dq <= 1e-12:
                spread_costs[asset] = 0.0
                impact_costs[asset] = 0.0
                participations[asset] = 0.0
                continue

            half_spread = float(self.half_spread_bps.get(asset, self.default_half_spread_bps)) / 10_000.0
            sigma_daily = float(max(daily_volatility.get(asset, 0.005), 1e-6))
            adv = float(max(adv_dollar.get(asset, 1e8), 1.0))

            participation = dq / adv
            participations[asset] = participation

            spread_usd = half_spread * dq
            impact_rate = self.impact_coeff_y * sigma_daily * np.sqrt(participation)
            impact_usd = impact_rate * dq

            spread_costs[asset] = spread_usd
            impact_costs[asset] = impact_usd

        per_asset_total = pd.Series(
            {a: spread_costs[a] + impact_costs[a] for a in assets},
            dtype=float,
        )
        per_asset_part = pd.Series(participations, dtype=float)
        total_spread = float(sum(spread_costs.values()))
        total_impact = float(sum(impact_costs.values()))
        total_usd = total_spread + total_impact
        total_pct = total_usd / float(aum) if aum > 0 else 0.0

        return ExecutionCostBreakdown(
            total_cost_usd=total_usd,
            total_cost_pct=total_pct,
            spread_cost_usd=total_spread,
            impact_cost_usd=total_impact,
            turnover=turnover,
            max_participation_rate=float(per_asset_part.max()) if len(per_asset_part) > 0 else 0.0,
            per_asset_cost_usd=per_asset_total,
            per_asset_participation=per_asset_part,
        )
