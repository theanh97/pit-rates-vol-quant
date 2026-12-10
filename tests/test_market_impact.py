"""Unit tests for Square-Root Market Impact formulas and CVXPY Mean-CVaR optimization."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtest.market_impact import SquareRootMarketImpactModel
from backtest.optimizer import MeanCVaROptimizer


def test_zero_trade_produces_zero_cost() -> None:
    """Verify no spread or market impact cost is charged when weights do not change."""
    model = SquareRootMarketImpactModel(impact_coeff_y=0.5)
    w = pd.Series({"SHY": 0.25, "IEF": 0.25, "TLT": 0.25, "SPY": 0.25})
    vol = pd.Series({"SHY": 0.002, "IEF": 0.005, "TLT": 0.010, "SPY": 0.012})
    adv = pd.Series({"SHY": 2e8, "IEF": 5e8, "TLT": 1.5e9, "SPY": 2.5e10})

    res = model.compute_rebalance_cost(w, w, aum=1e8, daily_volatility=vol, adv_dollar=adv)
    assert res.total_cost_usd == pytest.approx(0.0)
    assert res.spread_cost_usd == pytest.approx(0.0)
    assert res.impact_cost_usd == pytest.approx(0.0)
    assert res.turnover == pytest.approx(0.0)


def test_square_root_scaling_of_market_impact() -> None:
    """Verify impact rate scales with sqrt(Q) (4x order size -> 2x impact rate per dollar)."""
    model = SquareRootMarketImpactModel(
        impact_coeff_y=0.5,
        half_spread_bps={"TLT": 0.0, "SHY": 0.0},
    )
    w_prev = pd.Series({"TLT": 0.0, "SHY": 1.0})
    w_small = pd.Series({"TLT": 0.10, "SHY": 0.90})
    w_large = pd.Series({"TLT": 0.40, "SHY": 0.60})  # 4x larger trade

    vol = pd.Series({"TLT": 0.01, "SHY": 0.001})
    adv = pd.Series({"TLT": 1e9, "SHY": 1e9})

    res_small = model.compute_rebalance_cost(w_prev, w_small, aum=1e8, daily_volatility=vol, adv_dollar=adv)
    res_large = model.compute_rebalance_cost(w_prev, w_large, aum=1e8, daily_volatility=vol, adv_dollar=adv)

    # Impact USD scales as Q^(3/2), so 4x trade -> 8x dollar impact (2x impact rate per dollar traded)
    assert res_large.impact_cost_usd / res_small.impact_cost_usd == pytest.approx(8.0, rel=1e-6)


def test_impact_increases_with_vol_and_decreases_with_adv() -> None:
    """Verify market impact scales linearly with volatility and inversely with sqrt(ADV)."""
    model = SquareRootMarketImpactModel(
        impact_coeff_y=0.5,
        half_spread_bps={"TLT": 0.0, "SHY": 0.0},
    )
    w_prev = pd.Series({"TLT": 0.2, "SHY": 0.8})
    w_new = pd.Series({"TLT": 0.4, "SHY": 0.6})

    vol_low = pd.Series({"TLT": 0.01, "SHY": 0.002})
    vol_high = pd.Series({"TLT": 0.02, "SHY": 0.004})
    adv_high = pd.Series({"TLT": 4e9, "SHY": 4e9})
    adv_low = pd.Series({"TLT": 1e9, "SHY": 1e9})

    c_base = model.compute_rebalance_cost(w_prev, w_new, aum=1e8, daily_volatility=vol_low, adv_dollar=adv_high)
    c_vol2x = model.compute_rebalance_cost(w_prev, w_new, aum=1e8, daily_volatility=vol_high, adv_dollar=adv_high)
    c_adv_quarter = model.compute_rebalance_cost(w_prev, w_new, aum=1e8, daily_volatility=vol_low, adv_dollar=adv_low)

    assert c_vol2x.impact_cost_usd / c_base.impact_cost_usd == pytest.approx(2.0, rel=1e-6)
    assert c_adv_quarter.impact_cost_usd / c_base.impact_cost_usd == pytest.approx(2.0, rel=1e-6)


def test_mean_cvar_optimizer_constraints_and_turnover_penalty() -> None:
    """Verify Mean-CVaR optimizer satisfies simplex/box constraints and penalizes turnover."""
    rng = np.random.default_rng(42)
    assets = ["SHY", "IEF", "TLT", "SPY"]
    scenarios = pd.DataFrame(
        rng.normal(loc=[0.0001, 0.0002, 0.0003, 0.0005], scale=[0.001, 0.004, 0.009, 0.011], size=(120, 4)),
        columns=assets,
    )
    mu = pd.Series({"SHY": 0.0001, "IEF": 0.0002, "TLT": 0.0004, "SPY": 0.0008})
    prev_w = pd.Series({"SHY": 0.55, "IEF": 0.35, "TLT": 0.05, "SPY": 0.05})

    opt_low_tc = MeanCVaROptimizer(
        lambda_risk=2.0, lambda_tc=0.0001, min_weight=0.0, max_weight=0.60, target_vol_annual=None
    )
    opt_high_tc = MeanCVaROptimizer(
        lambda_risk=2.0, lambda_tc=0.05, min_weight=0.0, max_weight=0.60, target_vol_annual=None
    )

    res_low = opt_low_tc.optimize(mu, scenarios, prev_weights=prev_w)
    res_high = opt_high_tc.optimize(mu, scenarios, prev_weights=prev_w)

    for res in (res_low, res_high):
        assert res.weights.sum() == pytest.approx(1.0, abs=1e-6)
        assert (res.weights >= -1e-6).all()
        assert (res.weights <= 0.60 + 1e-6).all()

    assert res_high.turnover <= res_low.turnover + 1e-6
