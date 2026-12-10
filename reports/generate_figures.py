"""Generate institutional research figures and summary tables for the Quarto paper."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from backtest.engine import (
    NetOfCostBacktestEngine,
    classify_macro_regimes,
    compute_performance_metrics,
)
from backtest.market_impact import SquareRootMarketImpactModel
from backtest.optimizer import MeanCVaROptimizer
from data_pit.connectors import SyntheticPITDataGenerator
from data_pit.pit_database import PITDatabase
from data_pit.schemas import load_yaml_config
from features.pipeline import build_feature_pipeline
from models.benchmarks import GarchForecaster, HARRVForecaster, RandomWalkForecaster
from models.deep_learning import NBEATSForecaster, PatchTSTForecaster
from models.hybrid_ml import EconometricLinearForecaster, MonotonicLightGBMForecaster
from validation.stat_tests import evaluate_forecast_table
from validation.walk_forward import PurgedEmbargoedWalkForwardCV, run_walk_forward_evaluation

matplotlib.use("Agg")


def generate_research_artifacts(
    output_dir: str | Path = "reports/figures",
    n_days: int = 550,
    seed: int = 42,
) -> dict[str, Path]:
    """Run the full PIT research pipeline and save figures + CSV summary tables."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    model_cfg = load_yaml_config("configs/model_params.yaml")
    bt_cfg = load_yaml_config("configs/backtest_config.yaml")

    bundle = SyntheticPITDataGenerator(seed=seed).generate(n_days=n_days)
    with PITDatabase(":memory:") as db:
        db.ingest_macro_vintages(bundle.macro_vintages)
        db.ingest_rates(bundle.rates)
        db.ingest_etfs(bundle.market_etfs)
        db.ingest_vol_indices(bundle.vol_indices)
        pit_dataset = db.build_pit_dataset()

    pipe = build_feature_pipeline(pit_dataset, model_config=model_cfg)

    # 1. Walk-Forward OOS Evaluation across all model families
    cv = PurgedEmbargoedWalkForwardCV(
        window_type="expanding",
        min_train_days=220,
        test_step_days=63,
        embargo_days=5,
    )
    factories = {
        "random_walk": lambda: RandomWalkForecaster(),
        "har_rv": lambda: HARRVForecaster(),
        "garch_1_1": lambda: GarchForecaster(horizon=5),
        "econometric_ridge": lambda: EconometricLinearForecaster(penalty="ridge", alpha=10.0),
        "monotonic_lgbm": lambda: MonotonicLightGBMForecaster(n_estimators=100, seed=seed),
        "nbeats": lambda: NBEATSForecaster(
            lookback_window=15, hidden_size=32, num_blocks=2, epochs=12, seed=seed
        ),
        "patchtst": lambda: PatchTSTForecaster(
            lookback_window=15, patch_len=5, stride=2, d_model=16, nhead=2, num_layers=1, epochs=12, seed=seed
        ),
    }

    valid_idx = pipe.features["rv_22d"].notna()
    oos_df = run_walk_forward_evaluation(
        model_factories=factories,
        X=pipe.features.loc[valid_idx],
        y=pipe.target_rv.loc[valid_idx],
        label_end_dates=pipe.label_end_dates.loc[valid_idx],
        cv=cv,
    )
    forecast_table = evaluate_forecast_table(
        oos_df,
        benchmark_col="har_rv",
        horizon=5,
        loss_type="qlike",
        mcs_alpha=0.05,
        mcs_n_bootstrap=300,
        seed=seed,
    )
    forecast_csv = out_path / "forecast_summary.csv"
    forecast_table.to_csv(forecast_csv)

    # 2. Net-of-Cost Backtest with Mean-CVaR & Square-Root Market Impact
    opt_cfg = bt_cfg["optimizer"]
    mi_cfg = bt_cfg["market_impact"]
    optimizer = MeanCVaROptimizer(
        cvar_alpha=float(opt_cfg["cvar_alpha"]),
        lambda_risk=float(opt_cfg["lambda_risk"]),
        lambda_tc=float(opt_cfg["lambda_tc"]),
        min_weight=float(opt_cfg["min_weight"]),
        max_weight=float(opt_cfg["max_weight"]),
        target_vol_annual=float(opt_cfg["target_vol_annual"]),
        cash_proxy=str(bt_cfg["universe"]["cash_proxy"]),
    )
    impact_model = SquareRootMarketImpactModel(
        impact_coeff_y=float(mi_cfg["impact_coeff_y"]),
        half_spread_bps=dict(mi_cfg["half_spread_bps"]),
    )
    engine = NetOfCostBacktestEngine(
        optimizer=optimizer,
        impact_model=impact_model,
        initial_aum=float(mi_cfg["initial_aum"]),
        rebalance_frequency=str(bt_cfg["backtest"]["rebalance_frequency"]),
        scenario_window_days=int(opt_cfg["scenario_window_days"]),
    )
    bt_res = engine.run(
        etf_returns=pipe.etf_returns,
        adv_dollar=pipe.adv_dollar,
        predicted_rate_vol=oos_df["monotonic_lgbm"],
        realized_rate_vol_22d=pipe.features["rv_22d"],
        assets=list(bt_cfg["universe"]["assets"]),
    )
    bt_csv = out_path / "backtest_summary.csv"
    pd.Series(bt_res.summary_metrics, name="value").to_csv(bt_csv)

    # 3. Regime Analysis Table
    regimes = classify_macro_regimes(pit_dataset["rates"], pipe.features["MOVE"])
    aligned_regimes = regimes.reindex(bt_res.daily_ledger.index).fillna("Neutral / Range-Bound")
    regime_rows: list[dict[str, object]] = []
    for regime_name, grp in bt_res.daily_ledger.groupby(aligned_regimes):
        m = compute_performance_metrics(grp["net_return"])
        regime_rows.append({"regime": regime_name, "days": len(grp), **m})
    regime_df = pd.DataFrame(regime_rows).set_index("regime")
    regime_csv = out_path / "regime_summary.csv"
    regime_df.to_csv(regime_csv)

    # Figure 1: Nelson-Siegel Term Structure Factors
    fig1_path = out_path / "nelson_siegel_factors.png"
    fig, ax = plt.subplots(figsize=(10, 4.5))
    pipe.features[["ns_level", "ns_slope", "ns_curvature"]].plot(ax=ax, linewidth=1.4)
    ax.set_title("Dynamic Nelson-Siegel US Treasury Term-Structure Factors")
    ax.set_ylabel("Factor Value (%)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig1_path, dpi=150)
    plt.close(fig)

    # Figure 2: Gross vs. Net-of-Cost Equity Curve
    fig2_path = out_path / "equity_curve_net_of_cost.png"
    fig, ax = plt.subplots(figsize=(10, 4.5))
    (bt_res.daily_ledger["gross_nav"] / float(mi_cfg["initial_aum"])).plot(
        ax=ax, label="Gross NAV (Zero Cost)", linestyle="--", linewidth=1.4
    )
    (bt_res.daily_ledger["net_nav"] / float(mi_cfg["initial_aum"])).plot(
        ax=ax, label="Net-of-Cost NAV (Spread + Sqrt Market Impact)", linewidth=1.8
    )
    ax.set_title("Mean-CVaR Multi-Asset Portfolio: Gross vs. Net-of-Cost Cumulative Growth")
    ax.set_ylabel("Growth of $1")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig2_path, dpi=150)
    plt.close(fig)

    # Figure 3: SHAP Feature Attribution on Monotonic LightGBM
    fig3_path = out_path / "shap_attribution.png"
    train_mask = pipe.target_rv.notna() & pipe.features["rv_22d"].notna()
    X_shap = pipe.features.loc[train_mask].fillna(pipe.features.loc[train_mask].median())
    y_shap = pipe.target_rv.loc[train_mask]
    lgbm_full = MonotonicLightGBMForecaster(n_estimators=100, seed=seed).fit(X_shap, y_shap)
    explainer = shap.TreeExplainer(lgbm_full.fitted_estimator)
    shap_vals = explainer.shap_values(X_shap.iloc[-150:])
    mean_abs_shap = pd.Series(
        np.mean(np.abs(shap_vals), axis=0), index=X_shap.columns
    ).sort_values(ascending=True).tail(12)

    fig, ax = plt.subplots(figsize=(9, 5))
    mean_abs_shap.plot(kind="barh", ax=ax, color="#2b5c8f")
    ax.set_title("Top 12 Econometric & Tail-Risk Drivers (Mean |SHAP| — Monotonic LightGBM)")
    ax.set_xlabel("Mean |SHAP Value| (Impact on Forecast Rate Volatility)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig3_path, dpi=150)
    plt.close(fig)

    # Figure 4: Regime Performance Bar Chart
    fig4_path = out_path / "regime_sharpe.png"
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    regime_df["sharpe"].plot(kind="bar", ax=ax, color="#3b7a57")
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_title("Net-of-Cost Sharpe Ratio Across Macroeconomic Regimes")
    ax.set_ylabel("Annualized Sharpe Ratio")
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig4_path, dpi=150)
    plt.close(fig)

    return {
        "forecast_csv": forecast_csv,
        "backtest_csv": bt_csv,
        "regime_csv": regime_csv,
        "fig_nelson_siegel": fig1_path,
        "fig_equity": fig2_path,
        "fig_shap": fig3_path,
        "fig_regime": fig4_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate research figures and summary CSVs.")
    parser.add_argument("--output-dir", default="reports/figures", help="Output directory for figures.")
    parser.add_argument("--n-days", type=int, default=550, help="Number of synthetic trading days.")
    args = parser.parse_args()
    outputs = generate_research_artifacts(output_dir=args.output_dir, n_days=args.n_days)
    for key, path in outputs.items():
        print(f"Generated {key}: {path}")


if __name__ == "__main__":
    main()
