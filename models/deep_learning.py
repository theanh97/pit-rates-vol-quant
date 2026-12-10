"""PyTorch deep learning time-series forecasters: N-BEATS and PatchTST."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from models.base import BaseForecaster


def _set_torch_seed(seed: int) -> None:
    """Set deterministic random seeds for PyTorch and NumPy."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_causal_windows(
    array: np.ndarray,
    lookback: int,
    prefix_history: np.ndarray | None = None,
) -> np.ndarray:
    """Construct strictly causal rolling sequence windows of shape (N, lookback, F).

    For row ``i``, the window contains rows ``[i - lookback + 1, ..., i]``—never any row ``> i``.
    When ``prefix_history`` (the tail of the training fold) is provided, it supplies context
    for the first ``lookback - 1`` rows of the test fold without any look-ahead bias.
    """
    n_rows, n_feats = array.shape
    if n_rows == 0:
        return np.empty((0, lookback, n_feats), dtype=np.float32)

    if prefix_history is not None and len(prefix_history) > 0:
        pad_needed = lookback - 1
        hist = prefix_history[-pad_needed:]
        if len(hist) < pad_needed:
            first_row = np.repeat(hist[:1], pad_needed - len(hist), axis=0)
            hist = np.vstack([first_row, hist])
        padded = np.vstack([hist, array])
    else:
        first_row = np.repeat(array[:1], lookback - 1, axis=0)
        padded = np.vstack([first_row, array])

    windows = np.lib.stride_tricks.sliding_window_view(padded, window_shape=lookback, axis=0)
    # sliding_window_view returns (N, F, lookback); transpose to (N, lookback, F)
    return np.ascontiguousarray(np.transpose(windows, (0, 2, 1)), dtype=np.float32)


class _NBEATSBlock(nn.Module):
    """Single generic N-BEATS block producing backcast and scalar forecast outputs."""

    def __init__(self, input_dim: int, hidden_size: int) -> None:
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
        )
        self.backcast_head = nn.Linear(hidden_size, input_dim)
        self.forecast_head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.fc(x)
        return self.backcast_head(h), self.forecast_head(h)


class _NBEATSNet(nn.Module):
    """Multi-block N-BEATS residual stack for multivariate lookback windows."""

    def __init__(self, input_dim: int, hidden_size: int = 64, num_blocks: int = 3) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [_NBEATSBlock(input_dim, hidden_size) for _ in range(num_blocks)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x.reshape(x.size(0), -1)
        forecast = torch.zeros((x.size(0), 1), device=x.device, dtype=x.dtype)
        for block in self.blocks:
            backcast, block_forecast = block(residual)
            residual = residual - backcast
            forecast = forecast + block_forecast
        return forecast.squeeze(-1)


class _PatchTSTNet(nn.Module):
    """Lightweight PatchTST encoder operating over temporal patches of multivariate features."""

    def __init__(
        self,
        lookback: int,
        n_features: int,
        patch_len: int = 5,
        stride: int = 2,
        d_model: int = 32,
        nhead: int = 4,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.patch_len = min(patch_len, lookback)
        self.stride = max(1, min(stride, self.patch_len))
        self.num_patches = max(1, (lookback - self.patch_len) // self.stride + 1)

        self.patch_proj = nn.Linear(self.patch_len * n_features, d_model)
        self.pos_emb = nn.Parameter(torch.zeros(1, self.num_patches, d_model))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=0.1,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, F)
        patches = x.unfold(dimension=1, size=self.patch_len, step=self.stride)
        # patches: (B, num_patches, F, patch_len) -> flatten last two dims
        b_size, n_patches, _, _ = patches.shape
        tokens = patches.reshape(b_size, n_patches, -1)
        z = self.patch_proj(tokens) + self.pos_emb[:, :n_patches, :]
        encoded = self.encoder(z)
        pooled = encoded.mean(dim=1)
        return self.head(pooled).squeeze(-1)


class _BaseTorchSequenceForecaster(BaseForecaster):
    """Shared training loop with strictly in-fold scaling, causal windowing, and early stopping."""

    def __init__(
        self,
        lookback_window: int = 22,
        epochs: int = 25,
        batch_size: int = 32,
        learning_rate: float = 1e-3,
        patience: int = 5,
        clip_positive: bool = True,
        seed: int = 42,
        name: str = "torch_forecaster",
    ) -> None:
        self.lookback_window = lookback_window
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.patience = patience
        self.clip_positive = clip_positive
        self.seed = seed
        self.name = name

        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model: nn.Module | None = None
        self._feature_names: list[str] = []
        self._medians: np.ndarray | None = None
        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None
        self._y_mean: float = 0.0
        self._y_std: float = 1.0
        self._train_tail: np.ndarray | None = None

    def _build_network(self, n_features: int) -> nn.Module:
        raise NotImplementedError

    def _transform_x(self, X: pd.DataFrame) -> np.ndarray:
        assert self._medians is not None and self._mean is not None and self._std is not None
        arr = X[self._feature_names].to_numpy(dtype=np.float32)
        nan_mask = np.isnan(arr)
        if nan_mask.any():
            arr = np.where(nan_mask, self._medians[None, :], arr)
        return (arr - self._mean[None, :]) / self._std[None, :]

    def fit(self, X: pd.DataFrame, y: pd.Series) -> _BaseTorchSequenceForecaster:
        _set_torch_seed(self.seed)
        self._feature_names = list(X.columns)

        mask = y.notna().to_numpy()
        x_raw = X.loc[mask, self._feature_names].to_numpy(dtype=np.float32)
        y_raw = y.loc[mask].to_numpy(dtype=np.float32)

        self._medians = np.nan_to_num(np.nanmedian(x_raw, axis=0), nan=0.0).astype(np.float32)
        x_imp = np.where(np.isnan(x_raw), self._medians[None, :], x_raw)
        self._mean = x_imp.mean(axis=0).astype(np.float32)
        self._std = np.where(x_imp.std(axis=0) < 1e-6, 1.0, x_imp.std(axis=0)).astype(np.float32)
        x_scaled = (x_imp - self._mean[None, :]) / self._std[None, :]

        # Save strictly historical training tail to provide causal context at start of test fold
        self._train_tail = x_scaled[-(self.lookback_window - 1) :].copy() if self.lookback_window > 1 else None

        self._y_mean = float(np.mean(y_raw))
        self._y_std = float(np.std(y_raw)) if float(np.std(y_raw)) > 1e-6 else 1.0
        y_scaled = (y_raw - self._y_mean) / self._y_std

        windows = _build_causal_windows(x_scaled, lookback=self.lookback_window)
        n_samples = len(windows)

        # Chronological internal validation split (last 15%) with 5-day gap for early stopping
        val_size = max(8, int(0.15 * n_samples)) if n_samples >= 40 else 0
        gap = min(5, max(0, n_samples - val_size - 10))
        train_end = n_samples - val_size - gap if val_size > 0 else n_samples

        x_tr = torch.tensor(windows[:train_end], dtype=torch.float32)
        y_tr = torch.tensor(y_scaled[:train_end], dtype=torch.float32)
        loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=self.batch_size, shuffle=False)

        self._model = self._build_network(n_features=len(self._feature_names)).to(self._device)
        optimizer = torch.optim.Adam(self._model.parameters(), lr=self.learning_rate, weight_decay=1e-4)
        loss_fn = nn.MSELoss()

        best_val_loss = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        stale_epochs = 0

        x_val = (
            torch.tensor(windows[n_samples - val_size :], dtype=torch.float32, device=self._device)
            if val_size > 0
            else None
        )
        y_val = (
            torch.tensor(y_scaled[n_samples - val_size :], dtype=torch.float32, device=self._device)
            if val_size > 0
            else None
        )

        for _ in range(self.epochs):
            self._model.train()
            for bx, by in loader:
                bx = bx.to(self._device)
                by = by.to(self._device)
                optimizer.zero_grad()
                pred = self._model(bx)
                loss = loss_fn(pred, by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self._model.parameters(), max_norm=1.0)
                optimizer.step()

            if x_val is not None and y_val is not None:
                self._model.eval()
                with torch.no_grad():
                    val_loss = float(loss_fn(self._model(x_val), y_val).item())
                if val_loss < best_val_loss - 1e-6:
                    best_val_loss = val_loss
                    best_state = {k: v.detach().cpu().clone() for k, v in self._model.state_dict().items()}
                    stale_epochs = 0
                else:
                    stale_epochs += 1
                    if stale_epochs >= self.patience:
                        break

        if best_state is not None:
            self._model.load_state_dict(best_state)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self._model is None:
            raise RuntimeError(f"{self.name} must be fitted before calling predict().")

        x_scaled = self._transform_x(X)
        windows = _build_causal_windows(
            x_scaled,
            lookback=self.lookback_window,
            prefix_history=self._train_tail,
        )
        self._model.eval()
        with torch.no_grad():
            tensor_x = torch.tensor(windows, dtype=torch.float32, device=self._device)
            preds_scaled = self._model(tensor_x).cpu().numpy().astype(float)

        preds = preds_scaled * self._y_std + self._y_mean
        if self.clip_positive:
            preds = np.clip(preds, 1e-6, None)
        return preds


class NBEATSForecaster(_BaseTorchSequenceForecaster):
    """N-BEATS residual neural forecaster conforming to ``BaseForecaster``."""

    def __init__(
        self,
        lookback_window: int = 22,
        hidden_size: int = 64,
        num_blocks: int = 3,
        epochs: int = 25,
        batch_size: int = 32,
        learning_rate: float = 1e-3,
        patience: int = 5,
        clip_positive: bool = True,
        seed: int = 42,
        name: str = "nbeats",
    ) -> None:
        super().__init__(
            lookback_window=lookback_window,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            patience=patience,
            clip_positive=clip_positive,
            seed=seed,
            name=name,
        )
        self.hidden_size = hidden_size
        self.num_blocks = num_blocks

    def _build_network(self, n_features: int) -> nn.Module:
        return _NBEATSNet(
            input_dim=self.lookback_window * n_features,
            hidden_size=self.hidden_size,
            num_blocks=self.num_blocks,
        )

    def get_params(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "lookback_window": self.lookback_window,
            "hidden_size": self.hidden_size,
            "num_blocks": self.num_blocks,
            "epochs": self.epochs,
        }


class PatchTSTForecaster(_BaseTorchSequenceForecaster):
    """PatchTST Transformer forecaster conforming to ``BaseForecaster``."""

    def __init__(
        self,
        lookback_window: int = 22,
        patch_len: int = 5,
        stride: int = 2,
        d_model: int = 32,
        nhead: int = 4,
        num_layers: int = 2,
        epochs: int = 25,
        batch_size: int = 32,
        learning_rate: float = 1e-3,
        patience: int = 5,
        clip_positive: bool = True,
        seed: int = 42,
        name: str = "patchtst",
    ) -> None:
        super().__init__(
            lookback_window=lookback_window,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            patience=patience,
            clip_positive=clip_positive,
            seed=seed,
            name=name,
        )
        self.patch_len = patch_len
        self.stride = stride
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers

    def _build_network(self, n_features: int) -> nn.Module:
        return _PatchTSTNet(
            lookback=self.lookback_window,
            n_features=n_features,
            patch_len=self.patch_len,
            stride=self.stride,
            d_model=self.d_model,
            nhead=self.nhead,
            num_layers=self.num_layers,
        )

    def get_params(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "lookback_window": self.lookback_window,
            "patch_len": self.patch_len,
            "stride": self.stride,
            "d_model": self.d_model,
            "nhead": self.nhead,
            "num_layers": self.num_layers,
        }
