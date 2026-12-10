"""Fixed econometric benchmark models: Random Walk, HAR-RV, and GARCH(1,1) / EGARCH."""

from __future__ import annotations

from typing import Any, Literal, cast

import numpy as np
import pandas as pd
import statsmodels.api as sm
from arch import arch_model

from models.base import BaseForecaster


class RandomWalkForecaster(BaseForecaster):
    """Persistence benchmark predicting future realized volatility equal to recent RV."""

    def __init__(self, reference_col: str = "rv_5d", name: str = "random_walk") -> None:
        self.reference_col = reference_col
        self.name = name
        self._fallback_mean: float = 0.0

    def fit(self, X: pd.DataFrame, y: pd.Series) -> RandomWalkForecaster:
        self._fallback_mean = float(y.dropna().mean()) if len(y.dropna()) > 0 else 0.0
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.reference_col in X.columns:
            preds = X[self.reference_col].to_numpy(dtype=float)
            preds = np.where(np.isnan(preds), self._fallback_mean, preds)
            return np.clip(preds, 1e-6, None)
        return np.full(len(X), max(self._fallback_mean, 1e-6), dtype=float)

    def get_params(self) -> dict[str, Any]:
        return {"name": self.name, "reference_col": self.reference_col}


class HARRVForecaster(BaseForecaster):
    """Corsi (2009) Heterogeneous Autoregressive Realized Volatility (HAR-RV) model."""

    def __init__(
        self,
        use_log: bool = False,
        name: str = "har_rv",
    ) -> None:
        self.use_log = use_log
        self.name = name
        self._cols = (
            ["log_rv_1d", "log_rv_5d", "log_rv_22d"]
            if use_log
            else ["rv_1d", "rv_5d", "rv_22d"]
        )
        self._medians: pd.Series | None = None
        self._result: Any = None
        self._bias_correction: float = 1.0

    def fit(self, X: pd.DataFrame, y: pd.Series) -> HARRVForecaster:
        missing = [c for c in self._cols if c not in X.columns]
        if missing:
            raise KeyError(f"HARRVForecaster missing required columns: {missing}")

        x_sub = X[self._cols].copy()
        self._medians = x_sub.median()
        x_sub = x_sub.fillna(self._medians)

        y_clean = y.astype(float)
        mask = y_clean.notna() & x_sub.notna().all(axis=1)
        x_train = sm.add_constant(x_sub.loc[mask], has_constant="add")
        y_train = y_clean.loc[mask]

        if self.use_log:
            y_fit = np.log(y_train.clip(lower=1e-6))
            self._result = sm.OLS(y_fit, x_train).fit()
            resid = y_fit - self._result.fittedvalues
            self._bias_correction = float(np.exp(0.5 * np.var(resid)))
        else:
            self._result = sm.OLS(y_train, x_train).fit()
            self._bias_correction = 1.0
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self._result is None or self._medians is None:
            raise RuntimeError("HARRVForecaster must be fitted before calling predict().")

        x_sub = X[self._cols].fillna(self._medians)
        x_design = sm.add_constant(x_sub, has_constant="add")
        raw_pred = np.asarray(self._result.predict(x_design), dtype=float)
        if self.use_log:
            raw_pred = np.exp(raw_pred) * self._bias_correction
        return np.clip(raw_pred, 1e-6, None)

    def get_params(self) -> dict[str, Any]:
        return {"name": self.name, "use_log": self.use_log, "cols": self._cols}


class GarchForecaster(BaseForecaster):
    """GARCH(1,1) / EGARCH(1,1) conditional volatility forecaster using the ``arch`` package."""

    def __init__(
        self,
        p: int = 1,
        q: int = 1,
        vol_model: Literal["GARCH", "EGARCH", "garch", "egarch"] = "GARCH",
        dist: Literal["normal", "gaussian", "t", "studentst", "skewt", "ged"] = "normal",
        horizon: int = 5,
        innovation_col: str = "dy_bps",
        annualize: bool = True,
        name: str = "garch_1_1",
    ) -> None:
        self.p = p
        self.q = q
        self.vol_model = vol_model
        self.dist = dist
        self.horizon = horizon
        self.innovation_col = innovation_col
        self.annualize = annualize
        self.name = name

        self._omega: float = 0.0
        self._alpha: float = 0.05
        self._beta: float = 0.90
        self._uncond_var: float = 1.0
        self._last_cond_var: float = 1.0
        self._scale: float = float(np.sqrt(252.0)) if annualize else 1.0

    def fit(self, X: pd.DataFrame, y: pd.Series) -> GarchForecaster:
        if self.innovation_col not in X.columns:
            raise KeyError(
                f"GarchForecaster requires '{self.innovation_col}' column in X."
            )

        series = X[self.innovation_col].dropna().astype(float)
        self._uncond_var = max(float(series.var()), 1e-4)

        if len(series) < 30:
            self._omega = 0.05 * self._uncond_var
            self._alpha = 0.05
            self._beta = 0.90
            self._last_cond_var = self._uncond_var
            return self

        try:
            vol_key = cast(Literal["garch", "egarch"], self.vol_model.lower())
            am = arch_model(
                series,
                mean="zero",
                vol=vol_key,
                p=self.p,
                q=self.q,
                dist=self.dist,
                rescale=False,
            )
            res = am.fit(disp="off", show_warning=False)
            params = res.params
            self._omega = float(max(params.get("omega", 0.05 * self._uncond_var), 1e-8))
            self._alpha = float(np.clip(params.get("alpha[1]", 0.08), 0.0, 0.95))
            self._beta = float(np.clip(params.get("beta[1]", 0.88), 0.0, 0.98))
            if self._alpha + self._beta >= 0.995:
                total = self._alpha + self._beta
                self._alpha = 0.99 * self._alpha / total
                self._beta = 0.99 * self._beta / total
            cond_vol_arr = np.asarray(res.conditional_volatility, dtype=float)
            self._last_cond_var = float(cond_vol_arr[-1] ** 2)
        except Exception:
            self._omega = 0.05 * self._uncond_var
            self._alpha = 0.08
            self._beta = 0.87
            self._last_cond_var = self._uncond_var

        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Filter conditional variance causally through X and forecast h-step average volatility."""
        innovations = (
            X[self.innovation_col].fillna(0.0).to_numpy(dtype=float)
            if self.innovation_col in X.columns
            else np.zeros(len(X), dtype=float)
        )
        persistence = self._alpha + self._beta
        long_run_var = (
            self._omega / max(1.0 - persistence, 1e-4)
            if persistence < 0.999
            else self._uncond_var
        )

        sigma2 = self._last_cond_var
        preds = np.zeros(len(X), dtype=float)
        for idx, eps_t in enumerate(innovations):
            # Strictly causal 1-step variance update using innovation observed at date t
            sigma2 = max(
                self._omega + self._alpha * (eps_t**2) + self._beta * sigma2,
                1e-8,
            )
            # Multi-step analytical GARCH(1,1) average variance over [t+1, t+h]
            step_vars = [
                long_run_var + (persistence**k) * (sigma2 - long_run_var)
                for k in range(self.horizon)
            ]
            avg_var = max(float(np.mean(step_vars)), 1e-8)
            preds[idx] = np.sqrt(avg_var) * self._scale

        return preds

    def get_params(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "p": self.p,
            "q": self.q,
            "vol_model": self.vol_model,
            "horizon": self.horizon,
        }
