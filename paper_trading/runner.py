"""Daily automated paper trading runner and SQLite ledger logger."""

from __future__ import annotations

import argparse
import logging
import os
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backtest.market_impact import SquareRootMarketImpactModel
from backtest.optimizer import MeanCVaROptimizer, build_vol_scaled_scenarios
from data_pit.connectors import (
    AlfredConnector,
    FredRatesConnector,
    MarketDataConnector,
    SyntheticPITDataGenerator,
)
from data_pit.pit_database import PITDatabase
from data_pit.schemas import load_yaml_config
from features.pipeline import build_feature_pipeline
from models.hybrid_ml import MonotonicLightGBMForecaster, QuantileLightGBMForecaster

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


class PaperTradingLedger:
    """SQLite ledger storing daily signals, orders, execution costs, and simulated live NAV."""

    def __init__(self, db_path: str | Path = "paper_trading/ledger.sqlite") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path))

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS daily_signals (
                    run_timestamp TEXT NOT NULL,
                    as_of_date TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    asset TEXT NOT NULL,
                    pred_rate_vol REAL NOT NULL,
                    pred_rate_vol_q95 REAL NOT NULL,
                    target_weight REAL NOT NULL,
                    PRIMARY KEY (as_of_date, model_name, asset)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS orders (
                    as_of_date TEXT NOT NULL,
                    asset TEXT NOT NULL,
                    prev_weight REAL NOT NULL,
                    target_weight REAL NOT NULL,
                    delta_weight REAL NOT NULL,
                    est_cost_usd REAL NOT NULL,
                    participation_rate REAL NOT NULL,
                    PRIMARY KEY (as_of_date, asset)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS portfolio_nav (
                    as_of_date TEXT PRIMARY KEY,
                    gross_nav REAL NOT NULL,
                    net_nav REAL NOT NULL,
                    daily_return_gross REAL NOT NULL,
                    daily_return_net REAL NOT NULL,
                    turnover REAL NOT NULL,
                    total_cost_usd REAL NOT NULL
                )
                """
            )

    def get_latest_weights(self, assets: list[str]) -> pd.Series:
        """Load the most recent recorded target weights, or equal weights if ledger is empty."""
        with self._connect() as conn:
            row = conn.execute("SELECT MAX(as_of_date) FROM daily_signals").fetchone()
            if not row or row[0] is None:
                return pd.Series(1.0 / len(assets), index=assets, dtype=float)
            latest_date = row[0]
            rows = conn.execute(
                "SELECT asset, target_weight FROM daily_signals WHERE as_of_date = ?",
                (latest_date,),
            ).fetchall()
        weights = pd.Series(dict(rows), dtype=float).reindex(assets).fillna(0.0)
        total = float(weights.sum())
        return weights / total if total > 0 else pd.Series(1.0 / len(assets), index=assets, dtype=float)

    def get_latest_nav(self, default_aum: float) -> tuple[float, float]:
        """Return the latest (gross_nav, net_nav) from the ledger."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT gross_nav, net_nav FROM portfolio_nav ORDER BY as_of_date DESC LIMIT 1"
            ).fetchone()
        if not row:
            return default_aum, default_aum
        return float(row[0]), float(row[1])

    def log_daily_run(
        self,
        as_of_date: str,
        model_name: str,
        pred_rate_vol: float,
        pred_rate_vol_q95: float,
        prev_weights: pd.Series,
        target_weights: pd.Series,
        per_asset_cost_usd: pd.Series,
        per_asset_participation: pd.Series,
        gross_nav: float,
        net_nav: float,
        daily_return_gross: float,
        daily_return_net: float,
        turnover: float,
        total_cost_usd: float,
    ) -> None:
        """Persist signals, orders, and portfolio NAV idempotently for ``as_of_date``."""
        now_iso = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            for asset in target_weights.index:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO daily_signals
                    (run_timestamp, as_of_date, model_name, asset, pred_rate_vol, pred_rate_vol_q95, target_weight)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        now_iso,
                        as_of_date,
                        model_name,
                        str(asset),
                        float(pred_rate_vol),
                        float(pred_rate_vol_q95),
                        float(target_weights[asset]),
                    ),
                )
                delta_w = float(target_weights[asset] - prev_weights.get(asset, 0.0))
                conn.execute(
                    """
                    INSERT OR REPLACE INTO orders
                    (as_of_date, asset, prev_weight, target_weight, delta_weight, est_cost_usd, participation_rate)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        as_of_date,
                        str(asset),
                        float(prev_weights.get(asset, 0.0)),
                        float(target_weights[asset]),
                        delta_w,
                        float(per_asset_cost_usd.get(asset, 0.0)),
                        float(per_asset_participation.get(asset, 0.0)),
                    ),
                )
            conn.execute(
                """
                INSERT OR REPLACE INTO portfolio_nav
                (as_of_date, gross_nav, net_nav, daily_return_gross, daily_return_net, turnover, total_cost_usd)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    as_of_date,
                    float(gross_nav),
                    float(net_nav),
                    float(daily_return_gross),
                    float(daily_return_net),
                    float(turnover),
                    float(total_cost_usd),
                ),
            )


def _ingest_live_or_synthetic_data(
    db: PITDatabase,
    data_cfg: dict[str, Any],
    use_synthetic: bool,
) -> None:
    """Populate the PIT DuckDB instance from live APIs or deterministic synthetic fixtures."""
    if use_synthetic:
        logger.info("Running in synthetic offline mode.")
        bundle = SyntheticPITDataGenerator(seed=42).generate(n_days=400)
        db.ingest_macro_vintages(bundle.macro_vintages)
        db.ingest_rates(bundle.rates)
        db.ingest_etfs(bundle.market_etfs)
        db.ingest_vol_indices(bundle.vol_indices)
        return

    start_date = str(data_cfg["date_range"]["start_date"])
    cache_dir = data_cfg["storage"]["cache_dir"]

    rates_conn = FredRatesConnector(cache_dir=cache_dir)
    rates_ids = list(data_cfg["rates"].keys())
    rates_df = rates_conn.fetch_yield_series(rates_ids, start_date=start_date, use_cache=False)
    db.ingest_rates(rates_df)

    mkt_conn = MarketDataConnector(cache_dir=cache_dir)
    etf_tickers = list(data_cfg["etfs"].keys())
    etfs_df = mkt_conn.fetch_etfs(etf_tickers, start_date=start_date, use_cache=False)
    db.ingest_etfs(etfs_df)

    vol_map = {k: v["yahoo_ticker"] for k, v in data_cfg["vol_indices"].items()}
    vol_df = mkt_conn.fetch_vol_indices(vol_map, start_date=start_date, use_cache=False)
    if not vol_df.empty:
        db.ingest_vol_indices(vol_df)

    if os.getenv("FRED_API_KEY"):
        alfred = AlfredConnector(cache_dir=cache_dir)
        for macro_id in data_cfg["macro_vintages"]:
            vintages = alfred.fetch_vintages(
                macro_id, observation_start=start_date, use_cache=False
            )
            if not vintages.empty:
                db.ingest_macro_vintages(vintages)
    else:
        logger.warning(
            "FRED_API_KEY not set; skipping ALFRED macro vintage download and continuing with market/rates data."
        )


def run_paper_trade(
    config_dir: str | Path = "configs",
    ledger_path: str | Path | None = None,
    as_of_date: str | None = None,
    use_synthetic: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute one daily paper trading cycle and optionally persist to SQLite."""
    cfg_root = Path(config_dir)
    data_cfg = load_yaml_config(cfg_root / "data_sources.yaml")
    model_cfg = load_yaml_config(cfg_root / "model_params.yaml")
    bt_cfg = load_yaml_config(cfg_root / "backtest_config.yaml")

    db_path = ":memory:" if (use_synthetic or dry_run) else data_cfg["storage"]["duckdb_path"]
    with PITDatabase(db_path) as db:
        _ingest_live_or_synthetic_data(db, data_cfg, use_synthetic=use_synthetic)
        pit_dataset = db.build_pit_dataset(end_date=as_of_date)

    pipe = build_feature_pipeline(pit_dataset, model_config=model_cfg)
    latest_dt = pd.Timestamp(pipe.features.index[-1])
    as_of_str = latest_dt.strftime("%Y-%m-%d")

    # Strictly purged training set before latest_dt
    train_mask = (
        pipe.target_rv.notna()
        & pipe.label_end_dates.notna()
        & (pipe.label_end_dates < latest_dt)
        & pipe.features["rv_22d"].notna()
    )
    X_train = pipe.features.loc[train_mask]
    y_train = pipe.target_rv.loc[train_mask]
    X_latest = pipe.features.loc[[latest_dt]]

    lgb_params = model_cfg["models"]["lightgbm"]
    point_model = MonotonicLightGBMForecaster(
        monotonic_positive_features=lgb_params["monotonic_positive_features"],
        n_estimators=int(lgb_params["n_estimators"]),
        learning_rate=float(lgb_params["learning_rate"]),
        num_leaves=int(lgb_params["num_leaves"]),
        seed=int(model_cfg["seed"]),
    ).fit(X_train, y_train)
    pred_vol = float(point_model.predict(X_latest)[0])

    q_params = model_cfg["models"]["quantile_lgbm"]
    q_model = QuantileLightGBMForecaster(
        quantiles=q_params["quantiles"],
        n_estimators=int(q_params["n_estimators"]),
        learning_rate=float(q_params["learning_rate"]),
        seed=int(model_cfg["seed"]),
    ).fit(X_train, y_train)
    q_preds = q_model.predict_quantiles(X_latest)
    pred_vol_q95 = float(q_preds["q_95"].iloc[0])

    assets = list(bt_cfg["universe"]["assets"])
    opt_cfg = bt_cfg["optimizer"]
    mi_cfg = bt_cfg["market_impact"]

    resolved_ledger_path = ledger_path or bt_cfg["paper_trading"]["ledger_path"]
    ledger = PaperTradingLedger(resolved_ledger_path)
    prev_weights = ledger.get_latest_weights(assets)
    gross_nav_prev, net_nav_prev = ledger.get_latest_nav(float(mi_cfg["initial_aum"]))

    rets = pipe.etf_returns[assets].dropna()
    scen_window = int(opt_cfg["scenario_window_days"])
    hist_window = rets.iloc[-scen_window:]
    ewm_mu = hist_window.ewm(span=63, min_periods=20).mean().iloc[-1] * 0.5

    real_rv22 = float(pipe.features.loc[latest_dt, "rv_22d"])
    vol_ratio = pred_vol / real_rv22 if np.isfinite(real_rv22) and real_rv22 > 1e-6 else 1.0
    scenarios = build_vol_scaled_scenarios(hist_window, vol_scale_factor=vol_ratio)

    optimizer = MeanCVaROptimizer(
        cvar_alpha=float(opt_cfg["cvar_alpha"]),
        lambda_risk=float(opt_cfg["lambda_risk"]),
        lambda_tc=float(opt_cfg["lambda_tc"]),
        min_weight=float(opt_cfg["min_weight"]),
        max_weight=float(opt_cfg["max_weight"]),
        target_vol_annual=float(opt_cfg["target_vol_annual"]),
        cash_proxy=str(bt_cfg["universe"]["cash_proxy"]),
        solver=str(opt_cfg["solver"]),
    )
    opt_res = optimizer.optimize(ewm_mu, scenarios, prev_weights=prev_weights)

    impact_model = SquareRootMarketImpactModel(
        impact_coeff_y=float(mi_cfg["impact_coeff_y"]),
        half_spread_bps=dict(mi_cfg["half_spread_bps"]),
        max_participation_rate=float(mi_cfg["max_participation_rate"]),
    )
    daily_vol_latest = rets.iloc[-22:].std()
    adv_latest = pipe.adv_dollar[assets].ffill().iloc[-1]

    cost_info = impact_model.compute_rebalance_cost(
        prev_weights=prev_weights,
        target_weights=opt_res.weights,
        aum=net_nav_prev,
        daily_volatility=daily_vol_latest,
        adv_dollar=adv_latest,
    )

    latest_day_ret = rets.iloc[-1]
    daily_ret_gross = float((prev_weights * latest_day_ret).sum())
    daily_ret_net = daily_ret_gross - cost_info.total_cost_pct
    gross_nav = gross_nav_prev * (1.0 + daily_ret_gross)
    net_nav = net_nav_prev * (1.0 + daily_ret_net)

    summary = {
        "as_of_date": as_of_str,
        "pred_rate_vol": pred_vol,
        "pred_rate_vol_q95": pred_vol_q95,
        "target_weights": opt_res.weights.to_dict(),
        "turnover": cost_info.turnover,
        "total_cost_usd": cost_info.total_cost_usd,
        "net_nav": net_nav,
        "dry_run": dry_run,
    }

    if not dry_run:
        ledger.log_daily_run(
            as_of_date=as_of_str,
            model_name=point_model.name,
            pred_rate_vol=pred_vol,
            pred_rate_vol_q95=pred_vol_q95,
            prev_weights=prev_weights,
            target_weights=opt_res.weights,
            per_asset_cost_usd=cost_info.per_asset_cost_usd,
            per_asset_participation=cost_info.per_asset_participation,
            gross_nav=gross_nav,
            net_nav=net_nav,
            daily_return_gross=daily_ret_gross,
            daily_return_net=daily_ret_net,
            turnover=cost_info.turnover,
            total_cost_usd=cost_info.total_cost_usd,
        )
        logger.info("Logged paper trading cycle for %s to %s", as_of_str, resolved_ledger_path)
    else:
        logger.info("Dry-run completed for %s (ledger unchanged): %s", as_of_str, summary)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run daily point-in-time paper trading signal & execution logger."
    )
    parser.add_argument("--config-dir", default="configs", help="Path to YAML configs directory.")
    parser.add_argument("--ledger-path", default=None, help="Override SQLite ledger path.")
    parser.add_argument("--as-of-date", default=None, help="Optional YYYY-MM-DD cutoff date.")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use deterministic synthetic PIT dataset instead of live APIs.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run full inference without writing to the SQLite ledger.",
    )
    args = parser.parse_args()
    run_paper_trade(
        config_dir=args.config_dir,
        ledger_path=args.ledger_path,
        as_of_date=args.as_of_date,
        use_synthetic=args.synthetic,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
