"""Automated zero-leakage audit suite including the Future Perturbation Test."""

from __future__ import annotations

import numpy as np
import pandas as pd

from data_pit.connectors import SyntheticDatasetBundle, SyntheticPITDataGenerator
from data_pit.pit_database import PITDatabase
from features.pipeline import build_feature_pipeline
from models.benchmarks import HARRVForecaster
from models.deep_learning import NBEATSForecaster, PatchTSTForecaster
from models.hybrid_ml import EconometricLinearForecaster, MonotonicLightGBMForecaster
from validation.stat_tests import diebold_mariano_test, model_confidence_set
from validation.walk_forward import PurgedEmbargoedWalkForwardCV


def _perturb_bundle_after_cutoff(
    bundle: SyntheticDatasetBundle,
    cutoff_date: pd.Timestamp,
    seed: int = 999,
) -> SyntheticDatasetBundle:
    """Randomly perturb all market, rate, vol, and macro observations strictly after cutoff_date."""
    rng = np.random.default_rng(seed)

    rates = bundle.rates.copy()
    mask_r = rates["date"] > cutoff_date
    rates.loc[mask_r, "value"] = np.clip(
        rates.loc[mask_r, "value"] + rng.normal(0.0, 2.5, size=int(mask_r.sum())), 0.1, 15.0
    )

    vol = bundle.vol_indices.copy()
    mask_v = vol["date"] > cutoff_date
    vol.loc[mask_v, "value"] = np.clip(
        vol.loc[mask_v, "value"] * rng.uniform(0.4, 2.5, size=int(mask_v.sum())), 1.0, 300.0
    )

    etfs = bundle.market_etfs.copy()
    mask_e = etfs["date"] > cutoff_date
    mult = rng.uniform(0.5, 2.0, size=int(mask_e.sum()))
    for col in ["open", "high", "low", "close", "adj_close"]:
        etfs.loc[mask_e, col] = etfs.loc[mask_e, col] * mult
    etfs.loc[mask_e, "volume"] = etfs.loc[mask_e, "volume"] * rng.uniform(
        0.2, 3.0, size=int(mask_e.sum())
    )

    macro = bundle.macro_vintages.copy()
    mask_m = macro["realtime_start"] > cutoff_date
    macro.loc[mask_m, "value"] = macro.loc[mask_m, "value"] * rng.uniform(
        0.7, 1.4, size=int(mask_m.sum())
    )

    return SyntheticDatasetBundle(
        macro_vintages=macro,
        rates=rates,
        market_etfs=etfs,
        vol_indices=vol,
    )


def _run_pipeline_and_predict_at_cutoff(
    bundle: SyntheticDatasetBundle,
    cutoff_date: pd.Timestamp,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Ingest bundle into DuckDB, build features, train strictly before cutoff, and predict at cutoff."""
    with PITDatabase(":memory:") as db:
        db.ingest_macro_vintages(bundle.macro_vintages)
        db.ingest_rates(bundle.rates)
        db.ingest_etfs(bundle.market_etfs)
        db.ingest_vol_indices(bundle.vol_indices)
        pit_dataset = db.build_pit_dataset()

    pipe = build_feature_pipeline(pit_dataset)
    X_full = pipe.features
    y_full = pipe.target_rv
    end_dates = pipe.label_end_dates

    # Strictly purged training set: all label_end_dates must be strictly < cutoff_date
    train_mask = (
        y_full.notna()
        & end_dates.notna()
        & (end_dates < cutoff_date)
        & X_full["rv_22d"].notna()
    )
    X_train = X_full.loc[train_mask]
    y_train = y_full.loc[train_mask]
    X_eval = X_full.loc[[cutoff_date]]

    models = [
        HARRVForecaster(),
        EconometricLinearForecaster(penalty="ridge", alpha=10.0),
        MonotonicLightGBMForecaster(n_estimators=40, seed=42),
        NBEATSForecaster(lookback_window=10, hidden_size=16, num_blocks=2, epochs=5, seed=42),
        PatchTSTForecaster(
            lookback_window=10, patch_len=4, stride=2, d_model=16, nhead=2, num_layers=1, epochs=5, seed=42
        ),
    ]

    preds: dict[str, float] = {}
    for model in models:
        model.fit(X_train, y_train)
        preds[model.name] = float(model.predict(X_eval)[0])

    features_up_to_cutoff = X_full.loc[:cutoff_date]
    return features_up_to_cutoff, preds


def test_future_perturbation_zero_lookahead_bias() -> None:
    """Assert that perturbing all data after date T changes features and predictions at T by < 1e-12."""
    bundle_orig = SyntheticPITDataGenerator(seed=42).generate(n_days=260)
    all_dates = sorted(bundle_orig.rates["date"].unique())
    cutoff_date = pd.Timestamp(all_dates[180])

    bundle_perturbed = _perturb_bundle_after_cutoff(bundle_orig, cutoff_date=cutoff_date)

    feats_orig, preds_orig = _run_pipeline_and_predict_at_cutoff(bundle_orig, cutoff_date)
    feats_pert, preds_pert = _run_pipeline_and_predict_at_cutoff(bundle_perturbed, cutoff_date)

    # 1. Every single feature value on or before cutoff_date must be bitwise/1e-12 identical
    assert list(feats_orig.columns) == list(feats_pert.columns)
    for col in feats_orig.columns:
        a = feats_orig[col].to_numpy(dtype=float)
        b = feats_pert[col].to_numpy(dtype=float)
        np.testing.assert_allclose(
            a,
            b,
            atol=1e-12,
            rtol=0.0,
            equal_nan=True,
            err_msg=f"Look-ahead leakage detected in feature '{col}'!",
        )

    # 2. Every model prediction at cutoff_date must be identical within 1e-12
    for model_name in preds_orig:
        diff = abs(preds_orig[model_name] - preds_pert[model_name])
        assert diff <= 1e-12, (
            f"Look-ahead leakage detected in model '{model_name}': "
            f"orig={preds_orig[model_name]}, perturbed={preds_pert[model_name]}, diff={diff}"
        )


def test_purged_walk_forward_cv_prevents_label_overlap() -> None:
    """Assert no training observation's label_end_date touches or crosses test_start_date."""
    dates = pd.bdate_range("2020-01-01", periods=400)
    horizon = 10
    label_end_dates = pd.Series(dates, index=dates).shift(-horizon)
    valid = label_end_dates.notna()

    cv = PurgedEmbargoedWalkForwardCV(
        window_type="expanding",
        min_train_days=150,
        test_step_days=40,
        embargo_days=5,
    )

    folds = list(cv.split(dates[valid], label_end_dates[valid]))
    assert len(folds) >= 4
    for fold in folds:
        assert fold.purged_count >= horizon - 1
        train_ends = label_end_dates[valid].iloc[fold.train_idx]
        assert (train_ends < fold.test_start).all()


def test_dm_and_mcs_detect_superior_forecaster() -> None:
    """Verify Diebold-Mariano and Model Confidence Set identify a strictly lower-error model."""
    rng = np.random.default_rng(123)
    n = 250
    y_true = np.abs(rng.normal(10.0, 2.0, size=n)) + 2.0
    pred_good = y_true + rng.normal(0.0, 0.3, size=n)
    pred_bad = y_true + rng.normal(0.0, 2.5, size=n)

    dm = diebold_mariano_test(y_true, pred_good, pred_bad, horizon=5, loss_type="mse")
    assert dm.statistic < -3.0
    assert dm.p_value_one_sided < 0.01

    loss_df = pd.DataFrame(
        {
            "good_model": (y_true - pred_good) ** 2,
            "bad_model": (y_true - pred_bad) ** 2,
        }
    )
    mcs = model_confidence_set(loss_df, alpha=0.05, n_bootstrap=200, block_length=5, seed=42)
    assert "good_model" in mcs.included_models
    assert "bad_model" in mcs.excluded_models
