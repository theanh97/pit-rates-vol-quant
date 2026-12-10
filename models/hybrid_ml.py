"""Hybrid Econometric + Machine Learning models: Ridge/ElasticNet, Monotonic LightGBM, and Quantile LightGBM."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from models.base import BaseForecaster, BaseQuantileForecaster


class EconometricLinearForecaster(BaseForecaster):
    """Regularized linear hybrid combining HAR-RV, Nelson-Siegel, macro surprises, and tail risk."""

    def __init__(
        self,
        penalty: str = "ridge",
        alpha: float = 10.0,
        l1_ratio: float = 0.5,
        clip_positive: bool = True,
        name: str | None = None,
    ) -> None:
        self.penalty = penalty.lower()
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.clip_positive = clip_positive
        self.name = name or f"econometric_{self.penalty}"
        self._pipeline: Pipeline | None = None
        self._feature_names: list[str] = []

    def fit(self, X: pd.DataFrame, y: pd.Series) -> EconometricLinearForecaster:
        self._feature_names = list(X.columns)
        mask = y.notna()
        x_train = X.loc[mask, self._feature_names]
        y_train = y.loc[mask].astype(float)

        estimator: Any
        if self.penalty == "elastic_net":
            estimator = ElasticNet(alpha=self.alpha, l1_ratio=self.l1_ratio, max_iter=5000, random_state=42)
        else:
            estimator = Ridge(alpha=self.alpha, random_state=42)

        self._pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", estimator),
            ]
        )
        self._pipeline.fit(x_train, y_train)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self._pipeline is None:
            raise RuntimeError("EconometricLinearForecaster must be fitted before predict().")
        preds = np.asarray(self._pipeline.predict(X[self._feature_names]), dtype=float)
        if self.clip_positive:
            preds = np.clip(preds, 1e-6, None)
        return preds

    def get_params(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "penalty": self.penalty,
            "alpha": self.alpha,
            "l1_ratio": self.l1_ratio,
        }


class MonotonicLightGBMForecaster(BaseForecaster):
    """Gradient Boosted Trees with monotonic constraints on lagged volatility predictors."""

    def __init__(
        self,
        monotonic_positive_features: Sequence[str] = ("rv_1d", "rv_5d", "rv_22d", "VIX", "MOVE"),
        n_estimators: int = 200,
        learning_rate: float = 0.03,
        num_leaves: int = 15,
        min_child_samples: int = 25,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        reg_alpha: float = 1.0,
        reg_lambda: float = 5.0,
        clip_positive: bool = True,
        seed: int = 42,
        name: str = "monotonic_lgbm",
    ) -> None:
        self.monotonic_positive_features = tuple(monotonic_positive_features)
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.min_child_samples = min_child_samples
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.clip_positive = clip_positive
        self.seed = seed
        self.name = name

        self._model: lgb.LGBMRegressor | None = None
        self._feature_names: list[str] = []
        self._medians: pd.Series | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> MonotonicLightGBMForecaster:
        self._feature_names = list(X.columns)
        mask = y.notna()
        x_train = X.loc[mask, self._feature_names].copy()
        y_train = y.loc[mask].astype(float)

        self._medians = x_train.median().fillna(0.0)
        x_train = x_train.fillna(self._medians)

        constraints = [
            1 if col in self.monotonic_positive_features else 0
            for col in self._feature_names
        ]
        min_child = min(self.min_child_samples, max(5, len(x_train) // 5))

        self._model = lgb.LGBMRegressor(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            min_child_samples=min_child,
            subsample=self.subsample,
            subsample_freq=1,
            colsample_bytree=self.colsample_bytree,
            reg_alpha=self.reg_alpha,
            reg_lambda=self.reg_lambda,
            monotone_constraints=constraints,
            random_state=self.seed,
            n_jobs=1,
            verbose=-1,
        )
        self._model.fit(x_train, y_train)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self._model is None or self._medians is None:
            raise RuntimeError("MonotonicLightGBMForecaster must be fitted before predict().")
        x_eval = X[self._feature_names].fillna(self._medians)
        preds = np.asarray(self._model.predict(x_eval), dtype=float)
        if self.clip_positive:
            preds = np.clip(preds, 1e-6, None)
        return preds

    @property
    def fitted_estimator(self) -> lgb.LGBMRegressor:
        """Return underlying LightGBM estimator for SHAP attribution."""
        if self._model is None:
            raise RuntimeError("Model has not been fitted yet.")
        return self._model

    def get_params(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "monotonic_positive_features": list(self.monotonic_positive_features),
        }


class QuantileLightGBMForecaster(BaseQuantileForecaster):
    """Multi-quantile LightGBM forecaster estimating conditional VaR and Expected Shortfall (CVaR)."""

    def __init__(
        self,
        quantiles: Sequence[float] = (0.05, 0.50, 0.95),
        n_estimators: int = 150,
        learning_rate: float = 0.03,
        num_leaves: int = 15,
        min_child_samples: int = 25,
        seed: int = 42,
        name: str = "quantile_lgbm",
    ) -> None:
        self.quantiles = tuple(sorted(float(q) for q in quantiles))
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.min_child_samples = min_child_samples
        self.seed = seed
        self.name = name

        self._models: dict[float, lgb.LGBMRegressor] = {}
        self._feature_names: list[str] = []
        self._medians: pd.Series | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> QuantileLightGBMForecaster:
        self._feature_names = list(X.columns)
        mask = y.notna()
        x_train = X.loc[mask, self._feature_names].copy()
        y_train = y.loc[mask].astype(float)

        self._medians = x_train.median().fillna(0.0)
        x_train = x_train.fillna(self._medians)
        min_child = min(self.min_child_samples, max(5, len(x_train) // 5))

        self._models = {}
        for q in self.quantiles:
            model = lgb.LGBMRegressor(
                objective="quantile",
                alpha=q,
                n_estimators=self.n_estimators,
                learning_rate=self.learning_rate,
                num_leaves=self.num_leaves,
                min_child_samples=min_child,
                random_state=self.seed,
                n_jobs=1,
                verbose=-1,
            )
            model.fit(x_train, y_train)
            self._models[q] = model
        return self

    def predict_quantiles(
        self,
        X: pd.DataFrame,
        quantiles: Sequence[float] | None = None,
    ) -> pd.DataFrame:
        if not self._models or self._medians is None:
            raise RuntimeError("QuantileLightGBMForecaster must be fitted before predict().")

        target_qs = tuple(sorted(float(q) for q in (quantiles or self.quantiles)))
        x_eval = X[self._feature_names].fillna(self._medians)

        raw = np.column_stack(
            [np.asarray(self._models[q].predict(x_eval), dtype=float) for q in target_qs]
        )
        # Enforce non-crossing quantiles via row-wise sorting
        sorted_q = np.sort(raw, axis=1)
        cols = [f"q_{int(round(q * 100)):02d}" for q in target_qs]
        return pd.DataFrame(sorted_q, index=X.index, columns=cols)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return median (or central quantile) point forecast."""
        q_df = self.predict_quantiles(X)
        if "q_50" in q_df.columns:
            return q_df["q_50"].to_numpy(dtype=float)
        mid_idx = q_df.shape[1] // 2
        return q_df.iloc[:, mid_idx].to_numpy(dtype=float)

    def get_params(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "quantiles": list(self.quantiles),
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
        }
