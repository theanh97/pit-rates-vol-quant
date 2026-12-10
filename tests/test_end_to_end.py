"""End-to-end integration tests covering walk-forward evaluation, backtesting, and paper trading."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from backtest.engine import NetOfCostBacktestEngine
from backtest.market_impact import SquareRootMarketImpactModel
from backtest.optimizer import MeanCVaROptimizer
from data_pit.connectors import SyntheticPITDataGenerator
from data_pit.pit_database import PITDatabase
from features.pipeline import build_feature_pipeline
from models.benchmarks import GarchForecaster, HARRVForecaster, RandomWalkForecaster
from models.deep_learning import NBEATSForecaster, PatchTSTForecaster
from models.hybrid_ml import (
    EconometricLinearForecaster,
    MonotonicLightGBMForecaster,
    QuantileLightGBMForecaster,
)
from paper_trading.runner import run_paper_trade
from validation.stat_tests import evaluate_forecast_table
from validation.walk_forward import PurgedEmbargoedWalkForwardCV, run_walk_forward_evaluation


def test_end_to_end_walk_forward_and_backtest() -> None:
    """Verify full pipeline from synthetic PIT DB to OOS model comparison and net-of-cost backtest."""
    bundle = SyntheticPITDataGenerator(seed=42).generate(n_days=320)
    with PITDatabase(":memory:") as db:
        db.ingest_macro_vintages(bundle.macro_vintages)
        db.ingest_rates(bundle.rates)
        db.ingest_etfs(bundle.market_etfs)
        db.ingest_vol_indices(bundle.vol_indices)
        pit_dataset = db.build_pit_dataset()

    pipe = build_feature_pipeline(pit_dataset)
    valid = pipe.features["rv_22d"].notna()

    cv = PurgedEmbargoedWalkForwardCV(
        window_type="expanding",
        min_train_days=140,
        test_step_days=50,
        embargo_days=5,
    )
    factories = {
        "random_walk": lambda: RandomWalkForecaster(),
        "har_rv": lambda: HARRVForecaster(),
        "garch_1_1": lambda: GarchForecaster(horizon=5),
        "ridge": lambda: EconometricLinearForecaster(penalty="ridge", alpha=10.0),
        "monotonic_lgbm": lambda: MonotonicLightGBMForecaster(n_estimators=30, seed=42),
        "quantile_lgbm": lambda: QuantileLightGBMForecaster(n_estimators=30, seed=42),
        "nbeats": lambda: NBEATSForecaster(
            lookback_window=10, hidden_size=16, num_blocks=2, epochs=4, seed=42
        ),
        "patchtst": lambda: PatchTSTForecaster(
            lookback_window=10, patch_len=4, stride=2, d_model=16, nhead=2, num_layers=1, epochs=4, seed=42
        ),
    }

    oos_df = run_walk_forward_evaluation(
        model_factories=factories,
        X=pipe.features.loc[valid],
        y=pipe.target_rv.loc[valid],
        label_end_dates=pipe.label_end_dates.loc[valid],
        cv=cv,
    )
    assert len(oos_df) > 50
    assert set(factories.keys()).issubset(oos_df.columns)

    summary_table = evaluate_forecast_table(
        oos_df,
        benchmark_col="har_rv",
        horizon=5,
        loss_type="qlike",
        mcs_n_bootstrap=100,
    )
    assert len(summary_table) == len(factories)
    assert summary_table["in_mcs"].any()

    engine = NetOfCostBacktestEngine(
        optimizer=MeanCVaROptimizer(target_vol_annual=0.10),
        impact_model=SquareRootMarketImpactModel(),
        initial_aum=50_000_000.0,
        rebalance_frequency="W-FRI",
        scenario_window_days=63,
    )
    bt = engine.run(
        etf_returns=pipe.etf_returns,
        adv_dollar=pipe.adv_dollar,
        predicted_rate_vol=oos_df["monotonic_lgbm"],
        realized_rate_vol_22d=pipe.features["rv_22d"],
        assets=["SHY", "IEF", "TLT", "SPY"],
    )
    assert len(bt.daily_ledger) > 100
    assert (bt.daily_ledger["net_nav"] <= bt.daily_ledger["gross_nav"] + 1e-6).all()


def test_paper_trading_runner_writes_idempotent_sqlite_ledger(tmp_path: Path) -> None:
    """Verify paper trading runner executes offline and logs idempotently to SQLite."""
    ledger_file = tmp_path / "test_ledger.sqlite"
    res1 = run_paper_trade(
        config_dir="configs",
        ledger_path=ledger_file,
        use_synthetic=True,
        dry_run=False,
    )
    res2 = run_paper_trade(
        config_dir="configs",
        ledger_path=ledger_file,
        use_synthetic=True,
        dry_run=False,
    )
    assert res1["as_of_date"] == res2["as_of_date"]
    assert abs(sum(res1["target_weights"].values()) - 1.0) < 1e-6

    with sqlite3.connect(str(ledger_file)) as conn:
        nav_count = conn.execute("SELECT COUNT(*) FROM portfolio_nav").fetchone()[0]
        sig_count = conn.execute("SELECT COUNT(*) FROM daily_signals").fetchone()[0]
    assert nav_count == 1
    assert sig_count == 4
