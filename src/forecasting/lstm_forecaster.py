"""
Module: lstm_forecaster
Purpose: Production-grade 2-layer PyTorch LSTM neural network for multi-horizon,
         multi-quantile probabilistic time series forecasting of cloud workload demand.
         Trained with pinball (quantile) loss for uncertainty-aware commitment sizing.
"""

import copy
import logging
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------------------
# 1. Feature Preprocessing & Cyclical Encoding
# ------------------------------------------------------------------------------

def create_cyclical_features(df: pd.DataFrame, timestamp_col: str = "timestamp") -> pd.DataFrame:
    """
    Extracts cyclic hour-of-day and day-of-week sine/cosine features
    from timestamps to capture diurnal and weekly operational rhythms.
    """
    df_out = df.copy()
    if timestamp_col in df_out.columns:
        ts = pd.to_datetime(df_out[timestamp_col])
        hours = ts.dt.hour.values
        days = ts.dt.day_of_week.values

        df_out["hour_sin"] = np.sin(2.0 * np.pi * hours / 24.0)
        df_out["hour_cos"] = np.cos(2.0 * np.pi * hours / 24.0)
        df_out["day_sin"] = np.sin(2.0 * np.pi * days / 7.0)
        df_out["day_cos"] = np.cos(2.0 * np.pi * days / 7.0)
    else:
        # Fallback if no explicit timestamp: synthetic sequential hours
        n_rows = len(df_out)
        hours = np.arange(n_rows) % 24
        days = (np.arange(n_rows) // 24) % 7
        df_out["hour_sin"] = np.sin(2.0 * np.pi * hours / 24.0)
        df_out["hour_cos"] = np.cos(2.0 * np.pi * hours / 24.0)
        df_out["day_sin"] = np.sin(2.0 * np.pi * days / 7.0)
        df_out["day_cos"] = np.cos(2.0 * np.pi * days / 7.0)

    return df_out


# ------------------------------------------------------------------------------
# 2. PyTorch Dataset for Sliding-Window Sequences
# ------------------------------------------------------------------------------

class SlidingWindowDataset(Dataset):
    """
    Constructs multi-step lookback (X) and forward horizon (y) sequence pairs
    from multivariate continuous time series data.
    """
    def __init__(
        self,
        features: np.ndarray,
        targets: np.ndarray,
        lookback: int,
        horizon: int
    ):
        if len(features) != len(targets):
            raise ValueError("Features and targets must have identical length.")
        if len(features) < (lookback + horizon):
            raise ValueError(
                f"Series length ({len(features)}) is shorter than lookback + horizon ({lookback + horizon})."
            )

        self.lookback = lookback
        self.horizon = horizon
        self.n_samples = len(features) - lookback - horizon + 1

        self.X = np.empty((self.n_samples, lookback, features.shape[1]), dtype=np.float32)
        self.y = np.empty((self.n_samples, horizon), dtype=np.float32)

        for i in range(self.n_samples):
            self.X[i] = features[i : i + lookback]
            self.y[i] = targets[i + lookback : i + lookback + horizon]

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return torch.from_numpy(self.X[idx]), torch.from_numpy(self.y[idx])


# ------------------------------------------------------------------------------
# 3. Pinball (Quantile) Loss Function for PyTorch
# ------------------------------------------------------------------------------

class PinballLoss(nn.Module):
    """
    Multi-quantile pinball loss for training probabilistic neural networks.
    
    L_q(y, y_hat) = max(q * (y - y_hat), (1 - q) * (y_hat - y))
    """
    def __init__(self, quantiles: Sequence[float]):
        super().__init__()
        self.quantiles = list(quantiles)
        for q in self.quantiles:
            if not (0.0 < q < 1.0):
                raise ValueError(f"Quantile must be strictly within (0, 1), got {q}")

    def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        """
        y_pred: (batch_size, horizon, num_quantiles)
        y_true: (batch_size, horizon)
        """
        y_true_expanded = y_true.unsqueeze(-1)  # (batch_size, horizon, 1)
        losses = []
        for i, q in enumerate(self.quantiles):
            error = y_true_expanded - y_pred[..., i:i+1]
            q_loss = torch.maximum(q * error, (q - 1.0) * error)
            losses.append(q_loss)

        all_q_losses = torch.cat(losses, dim=-1)
        return torch.mean(all_q_losses)


# ------------------------------------------------------------------------------
# 4. 2-Layer Quantile LSTM Network Architecture
# ------------------------------------------------------------------------------

class QuantileLSTMNet(nn.Module):
    """
    Deep 2-layer LSTM architecture for probabilistic multi-horizon forecasting.
    
    Architecture:
    Input [B, Lookback, In_Features]
      -> LSTM Layer 1 (hidden_size_1)
      -> Dropout
      -> LSTM Layer 2 (hidden_size_2)
      -> Dropout
      -> Fully Connected Dense Projection -> [B, Horizon, Num_Quantiles]
    """
    def __init__(
        self,
        input_size: int,
        hidden_size_1: int = 64,
        hidden_size_2: int = 32,
        horizon: int = 24,
        quantiles: Sequence[float] = (0.10, 0.50, 0.90),
        dropout: float = 0.2
    ):
        super().__init__()
        self.horizon = horizon
        self.quantiles = list(quantiles)
        self.num_quantiles = len(self.quantiles)

        # Layer 1 LSTM
        self.lstm1 = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size_1,
            batch_first=True
        )
        self.dropout1 = nn.Dropout(p=dropout)

        # Layer 2 LSTM
        self.lstm2 = nn.LSTM(
            input_size=hidden_size_1,
            hidden_size=hidden_size_2,
            batch_first=True
        )
        self.dropout2 = nn.Dropout(p=dropout)

        # Output projection head: hidden_size_2 -> (horizon * num_quantiles)
        self.fc_head = nn.Sequential(
            nn.Linear(hidden_size_2, hidden_size_2),
            nn.ReLU(),
            nn.Linear(hidden_size_2, self.horizon * self.num_quantiles)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch_size, lookback, input_size)
        returns: (batch_size, horizon, num_quantiles)
        """
        # Pass through Layer 1
        out1, _ = self.lstm1(x)
        out1 = self.dropout1(out1)

        # Pass through Layer 2
        out2, _ = self.lstm2(out1)
        out2 = self.dropout2(out2)

        # Take final temporal state
        last_state = out2[:, -1, :]  # (batch_size, hidden_size_2)

        # Dense projection
        proj = self.fc_head(last_state)  # (batch_size, horizon * num_quantiles)

        # Reshape to (batch_size, horizon, num_quantiles)
        out = proj.view(-1, self.horizon, self.num_quantiles)
        return out


# ------------------------------------------------------------------------------
# 5. Production Forecaster Orchestrator (Scikit-Learn style API)
# ------------------------------------------------------------------------------

class QuantileLSTMForecaster:
    """
    High-level orchestrator for training, validating, saving, and inferencing
    with the 2-layer Quantile LSTM model.
    """
    def __init__(
        self,
        lookback: int = 72,
        horizon: int = 24,
        quantiles: Sequence[float] = (0.10, 0.50, 0.90),
        hidden_size_1: int = 64,
        hidden_size_2: int = 32,
        dropout: float = 0.2,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-5,
        batch_size: int = 32,
        seed: int = 42,
        device: Optional[str] = None
    ):
        self.lookback = lookback
        self.horizon = horizon
        self.quantiles = sorted(list(quantiles))
        self.hidden_size_1 = hidden_size_1
        self.hidden_size_2 = hidden_size_2
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.seed = seed

        # Set device
        if device is not None:
            self.device = torch.device(device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Scalers & model state
        self.target_scaler = StandardScaler()
        self.model: Optional[QuantileLSTMNet] = None
        self.criterion = PinballLoss(self.quantiles)
        self.feature_cols: List[str] = []
        self.is_fitted = False

        self._set_seed()

    def _set_seed(self) -> None:
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

    def _extract_arrays(
        self,
        df: pd.DataFrame,
        is_training: bool = False
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extracts feature matrix and target vector, handling feature scaling.
        """
        df_feats = create_cyclical_features(df)
        cyclical_cols = ["hour_sin", "hour_cos", "day_sin", "day_cos"]

        if is_training:
            self.feature_cols = ["demand_scaled"] + cyclical_cols
            demand_raw = df_feats[["demand_vcpu"]].values
            demand_scaled = self.target_scaler.fit_transform(demand_raw)
        else:
            demand_raw = df_feats[["demand_vcpu"]].values
            demand_scaled = self.target_scaler.transform(demand_raw)

        cyclical_feats = df_feats[cyclical_cols].values
        features = np.hstack([demand_scaled, cyclical_feats])
        targets = demand_scaled.flatten()

        return features, targets

    def fit(
        self,
        train_df: pd.DataFrame,
        val_df: Optional[pd.DataFrame] = None,
        epochs: int = 60,
        patience: int = 10,
        verbose: bool = False
    ) -> Dict[str, List[float]]:
        """
        Fits the 2-layer Quantile LSTM on train_df with early stopping on val_df.
        """
        self._set_seed()
        features_tr, targets_tr = self._extract_arrays(train_df, is_training=True)

        train_ds = SlidingWindowDataset(
            features=features_tr,
            targets=targets_tr,
            lookback=self.lookback,
            horizon=self.horizon
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            drop_last=False
        )

        val_loader = None
        if val_df is not None:
            features_val, targets_val = self._extract_arrays(val_df, is_training=False)
            if len(features_val) >= (self.lookback + self.horizon):
                val_ds = SlidingWindowDataset(
                    features=features_val,
                    targets=targets_val,
                    lookback=self.lookback,
                    horizon=self.horizon
                )
                val_loader = DataLoader(val_ds, batch_size=self.batch_size, shuffle=False)

        input_size = features_tr.shape[1]
        self.model = QuantileLSTMNet(
            input_size=input_size,
            hidden_size_1=self.hidden_size_1,
            hidden_size_2=self.hidden_size_2,
            horizon=self.horizon,
            quantiles=self.quantiles,
            dropout=self.dropout
        ).to(self.device)

        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=4
        )

        history: Dict[str, List[float]] = {"train_loss": [], "val_loss": []}
        best_val_loss = float("inf")
        best_weights = None
        epochs_no_improve = 0

        for epoch in range(1, epochs + 1):
            # --- Training phase ---
            self.model.train()
            batch_losses = []
            for batch_x, batch_y in train_loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)

                optimizer.zero_grad()
                pred = self.model(batch_x)
                loss = self.criterion(pred, batch_y)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=3.0)
                optimizer.step()

                batch_losses.append(loss.item())

            avg_train_loss = float(np.mean(batch_losses))
            history["train_loss"].append(avg_train_loss)

            # --- Validation phase ---
            if val_loader is not None:
                self.model.eval()
                val_batch_losses = []
                with torch.no_grad():
                    for batch_x, batch_y in val_loader:
                        batch_x = batch_x.to(self.device)
                        batch_y = batch_y.to(self.device)
                        pred = self.model(batch_x)
                        v_loss = self.criterion(pred, batch_y)
                        val_batch_losses.append(v_loss.item())

                avg_val_loss = float(np.mean(val_batch_losses))
                history["val_loss"].append(avg_val_loss)
                scheduler.step(avg_val_loss)

                if avg_val_loss < best_val_loss:
                    best_val_loss = avg_val_loss
                    best_weights = copy.deepcopy(self.model.state_dict())
                    epochs_no_improve = 0
                else:
                    epochs_no_improve += 1

                if verbose and (epoch % 10 == 0 or epoch == 1):
                    logger.info(
                        f"Epoch {epoch:03d}/{epochs:03d} | Train Pinball: {avg_train_loss:.4f} | Val Pinball: {avg_val_loss:.4f}"
                    )

                if epochs_no_improve >= patience:
                    if verbose:
                        logger.info(f"Early stopping triggered at epoch {epoch}")
                    break
            else:
                if verbose and (epoch % 10 == 0 or epoch == 1):
                    logger.info(f"Epoch {epoch:03d}/{epochs:03d} | Train Pinball: {avg_train_loss:.4f}")

        if best_weights is not None and self.model is not None:
            self.model.load_state_dict(best_weights)

        self.is_fitted = True
        return history

    def predict_horizon(self, input_df: pd.DataFrame) -> Dict[float, np.ndarray]:
        """
        Takes the trailing `lookback` hours of observations and predicts
        the next `horizon` hours across all configured quantiles.
        
        Returns:
            Dict mapping quantile q -> 1D numpy array of length `horizon` in raw vCPU units.
        """
        if not self.is_fitted or self.model is None:
            raise RuntimeError("Forecaster has not been fitted. Call .fit() first.")

        if len(input_df) < self.lookback:
            raise ValueError(
                f"Input history has length {len(input_df)}, but lookback={self.lookback} is required."
            )

        recent_df = input_df.iloc[-self.lookback:].copy()
        features, _ = self._extract_arrays(recent_df, is_training=False)

        x_tensor = torch.from_numpy(features).unsqueeze(0).to(self.device, dtype=torch.float32)

        self.model.eval()
        with torch.no_grad():
            pred_scaled = self.model(x_tensor).cpu().numpy()[0]  # (horizon, num_quantiles)

        # Inverse transform each quantile back to raw vCPU scale
        predictions: Dict[float, np.ndarray] = {}
        unscaled_quantiles = np.zeros_like(pred_scaled)

        for i, q in enumerate(self.quantiles):
            col_scaled = pred_scaled[:, i : i + 1]
            unscaled = self.target_scaler.inverse_transform(col_scaled).flatten()
            unscaled_quantiles[:, i] = np.maximum(unscaled, 0.0)

        # Monotonic sorting across quantiles to prevent quantile crossing
        unscaled_quantiles = np.sort(unscaled_quantiles, axis=1)

        for i, q in enumerate(self.quantiles):
            predictions[q] = unscaled_quantiles[:, i]

        return predictions

    def predict_rolling(
        self,
        full_df: pd.DataFrame,
        start_idx: int,
        step_hours: int = 24
    ) -> pd.DataFrame:
        """
        Performs rolling out-of-sample quantile forecasts across an evaluation period.
        Useful for simulating continuous multi-day commitment operations.
        """
        rows = []
        n_total = len(full_df)

        curr_idx = start_idx
        while curr_idx + self.horizon <= n_total:
            history_slice = full_df.iloc[:curr_idx]
            q_preds = self.predict_horizon(history_slice)

            future_slice = full_df.iloc[curr_idx : curr_idx + self.horizon]
            for h in range(self.horizon):
                ts = future_slice["timestamp"].iloc[h] if "timestamp" in future_slice.columns else curr_idx + h
                row = {
                    "timestamp": ts,
                    "actual_demand": float(future_slice["demand_vcpu"].iloc[h]),
                    "horizon_step": h + 1
                }
                for q, vals in q_preds.items():
                    row[f"p{int(q*100):02d}"] = float(vals[h])
                rows.append(row)

            curr_idx += step_hours

        return pd.DataFrame(rows)

    def save(self, filepath: Union[str, Path]) -> None:
        """Saves model weights, scaler, and hyperparameters."""
        if not self.is_fitted or self.model is None:
            raise RuntimeError("Cannot save an unfitted model.")

        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "model_state_dict": self.model.state_dict(),
            "target_scaler_mean": [float(m) for m in self.target_scaler.mean_],
            "target_scaler_scale": [float(s) for s in self.target_scaler.scale_],
            "lookback": self.lookback,
            "horizon": self.horizon,
            "quantiles": self.quantiles,
            "hidden_size_1": self.hidden_size_1,
            "hidden_size_2": self.hidden_size_2,
            "dropout": self.dropout,
            "feature_cols": self.feature_cols
        }
        torch.save(payload, path)
        logger.info(f"Saved QuantileLSTMForecaster checkpoint to {path}")

    @classmethod
    def load(cls, filepath: Union[str, Path], device: Optional[str] = None) -> "QuantileLSTMForecaster":
        """Loads a saved checkpoint and reconstructs the forecaster."""
        path = Path(filepath)
        try:
            payload = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            payload = torch.load(path, map_location="cpu")

        forecaster = cls(
            lookback=payload["lookback"],
            horizon=payload["horizon"],
            quantiles=payload["quantiles"],
            hidden_size_1=payload["hidden_size_1"],
            hidden_size_2=payload["hidden_size_2"],
            dropout=payload["dropout"],
            device=device
        )
        forecaster.feature_cols = payload["feature_cols"]
        forecaster.target_scaler.mean_ = np.array(payload["target_scaler_mean"], dtype=np.float64)
        forecaster.target_scaler.scale_ = np.array(payload["target_scaler_scale"], dtype=np.float64)
        forecaster.target_scaler.var_ = forecaster.target_scaler.scale_ ** 2
        forecaster.target_scaler.n_samples_seen_ = 1000

        forecaster.model = QuantileLSTMNet(
            input_size=len(payload["feature_cols"]),
            hidden_size_1=payload["hidden_size_1"],
            hidden_size_2=payload["hidden_size_2"],
            horizon=payload["horizon"],
            quantiles=payload["quantiles"],
            dropout=payload["dropout"]
        ).to(forecaster.device)

        forecaster.model.load_state_dict(payload["model_state_dict"])
        forecaster.is_fitted = True
        return forecaster
