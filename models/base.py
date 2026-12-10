"""Abstract base classes standardizing all econometric, ML, and deep learning forecasters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd


class BaseForecaster(ABC):
    """Unified interface for point-in-time forecasting models."""

    name: str = "base_forecaster"

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: pd.Series) -> BaseForecaster:
        """Fit the forecaster using strictly training-fold features and targets."""

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Generate out-of-sample point forecasts for each row in ``X``."""

    def get_params(self) -> dict[str, Any]:
        """Return model hyperparameters for logging and reproducibility."""
        return {"name": self.name}


class BaseQuantileForecaster(BaseForecaster):
    """Unified interface for distributional / quantile forecasting models (VaR & CVaR)."""

    @abstractmethod
    def predict_quantiles(
        self,
        X: pd.DataFrame,
        quantiles: Sequence[float] | None = None,
    ) -> pd.DataFrame:
        """Predict conditional quantiles for each observation in ``X``."""
