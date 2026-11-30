"""
Module: quantile_lgbm
Purpose: Fast tabular Quantile Gradient Boosted Decision Tree (LightGBM) forecaster
         predicting multi-horizon demand quantiles (p10, p50, p90) with residual
         anchoring to handle growing trends and enable TreeSHAP explainability.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Sequence, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.forecasting.lstm_forecaster import create_cyclical_features

logger = logging.getLogger(__name__)


def _linear_slope(values: np.ndarray) -> float:
    """Ordinary least-squares slope per hour over a 1-D window."""
    n = len(values)
    if n < 2:
        return 0.0
    x = np.arange(n, dtype=np.float64)
    x_centered = x - x.mean()
    denom = float(np.dot(x_centered, x_centered))
    if denom <= 0.0:
        return 0.0
    return float(np.dot(x_centered, values - values.mean()) / denom)


class QuantileLightGBMForecaster:
    """
    Multi-horizon Quantile LightGBM forecaster using anchor-residual targets
    (y_{t+h} - rolling_mean_24_t) so tree models extrapolate monotonic growth trends.
    """

    def __init__(
        self,
        lookback: int = 72,
        horizon: int = 24,
        quantiles: Sequence[float] = (0.10, 0.50, 0.90),
        n_estimators: int = 200,
        learning_rate: float = 0.05,
        num_leaves: int = 31,
        min_child_samples: int = 20,
        seed: int = 42,
    ) -> None:
        self.lookback = max(24, int(lookback))
        self.horizon = int(horizon)
        self.quantiles = sorted(float(q) for q in quantiles)
        for q in self.quantiles:
            if not (0.0 < q < 1.0):
                raise ValueError(f"Quantile must be in (0, 1), got {q}")

        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.min_child_samples = min_child_samples
        self.seed = seed

        self.models: Dict[float, lgb.LGBMRegressor] = {}
        self.feature_names: List[str] = []
        self.is_fitted = False

    def _build_step_features(
        self,
        history_vals: np.ndarray,
        cyclical_row: np.ndarray,
        horizon_step: int,
        anchor: float,
    ) -> List[float]:
        """Extract tabular features at forecast origin for a specific target horizon step."""
        last_val = float(history_vals[-1])
        win_24 = history_vals[-24:]
        win_72 = history_vals[-min(72, len(history_vals)) :]

        mean_24 = float(np.mean(win_24))
        std_24 = float(np.std(win_24))
        mean_72 = float(np.mean(win_72))
        slope_24 = _linear_slope(win_24)
        slope_72 = _linear_slope(win_72)

        lag_1_diff = last_val - float(history_vals[-2]) if len(history_vals) >= 2 else 0.0
        lag_24_diff = last_val - float(history_vals[-25]) if len(history_vals) >= 25 else 0.0
        same_hour_24_offset = (
            float(history_vals[-24 + ((horizon_step - 1) % 24)]) - anchor
            if len(history_vals) >= 24
            else 0.0
        )
        same_hour_168_offset = (
            float(history_vals[-168 + ((horizon_step - 1) % 168)]) - anchor
            if len(history_vals) >= 168
            else same_hour_24_offset
        )

        return [
            float(horizon_step),
            last_val - anchor,
            mean_24 - mean_72,
            std_24,
            slope_24,
            slope_72,
            lag_1_diff,
            lag_24_diff,
            same_hour_24_offset,
            same_hour_168_offset,
            float(cyclical_row[0]),  # target hour_sin
            float(cyclical_row[1]),  # target hour_cos
            float(cyclical_row[2]),  # target day_sin
            float(cyclical_row[3]),  # target day_cos
        ]

    @staticmethod
    def _feature_columns() -> List[str]:
        return [
            "horizon_step",
            "last_minus_anchor",
            "mean24_minus_mean72",
            "rolling_std_24h",
            "trend_slope_24h",
            "trend_slope_72h",
            "lag_1h_diff",
            "lag_24h_diff",
            "same_hour_yesterday_offset",
            "same_hour_last_week_offset",
            "target_hour_sin",
            "target_hour_cos",
            "target_day_sin",
            "target_day_cos",
        ]

    def _build_training_matrix(
        self,
        df: pd.DataFrame,
    ) -> Tuple[pd.DataFrame, np.ndarray]:
        """Build (X, y_residual) across all valid sliding origins and horizon steps."""
        df_cyc = create_cyclical_features(df)
        demands = df_cyc["demand_vcpu"].values.astype(np.float64)
        cyc_arr = df_cyc[["hour_sin", "hour_cos", "day_sin", "day_cos"]].values

        start_origin = max(24, self.lookback)
        max_origin = len(demands) - self.horizon
        if max_origin <= start_origin:
            raise ValueError(
                f"Series length ({len(demands)}) too short for lookback={self.lookback}, horizon={self.horizon}."
            )

        rows: List[List[float]] = []
        targets: List[float] = []

        for origin in range(start_origin, max_origin + 1):
            hist = demands[:origin]
            anchor = float(np.mean(hist[-24:]))
            for h in range(1, self.horizon + 1):
                target_idx = origin + h - 1
                rows.append(self._build_step_features(hist, cyc_arr[target_idx], h, anchor))
                targets.append(float(demands[target_idx] - anchor))

        self.feature_names = self._feature_columns()
        return pd.DataFrame(rows, columns=self.feature_names), np.asarray(targets, dtype=np.float64)

    def fit(
        self,
        train_df: pd.DataFrame,
        val_df: Optional[pd.DataFrame] = None,
    ) -> "QuantileLightGBMForecaster":
        """Fit one LightGBM quantile regressor per target quantile on anchor-residual targets."""
        X_train, y_train = self._build_training_matrix(train_df)

        eval_set = None
        if val_df is not None and len(val_df) >= self.lookback + self.horizon:
            combined_val = pd.concat([train_df.iloc[-self.lookback :], val_df], ignore_index=True)
            X_val, y_val = self._build_training_matrix(combined_val)
            eval_set = [(X_val, y_val)]

        self.models = {}
        for q in self.quantiles:
            model = lgb.LGBMRegressor(
                objective="quantile",
                alpha=q,
                n_estimators=self.n_estimators,
                learning_rate=self.learning_rate,
                num_leaves=self.num_leaves,
                min_child_samples=self.min_child_samples,
                subsample=0.85,
                colsample_bytree=0.85,
                random_state=self.seed,
                n_jobs=-1,
                verbose=-1,
            )
            if eval_set is not None:
                model.fit(
                    X_train,
                    y_train,
                    eval_set=eval_set,
                    callbacks=[lgb.early_stopping(stopping_rounds=25, verbose=False)],
                )
            else:
                model.fit(X_train, y_train)
            self.models[q] = model

        self.is_fitted = True
        return self

    def build_inference_features(self, input_df: pd.DataFrame) -> Tuple[pd.DataFrame, float]:
        """Construct the (horizon x n_features) inference matrix and baseline anchor."""
        if len(input_df) < 24:
            raise ValueError("input_df must have at least 24 hours of history.")

        df_cyc = create_cyclical_features(input_df)
        hist = df_cyc["demand_vcpu"].values.astype(np.float64)
        anchor = float(np.mean(hist[-24:]))

        # Build future timestamps/cyclical encoding for t+1..t+horizon.
        if "timestamp" in df_cyc.columns:
            last_ts = pd.to_datetime(df_cyc["timestamp"].iloc[-1])
            future_df = pd.DataFrame(
                {"timestamp": [last_ts + pd.Timedelta(hours=h) for h in range(1, self.horizon + 1)]}
            )
            future_cyc = create_cyclical_features(future_df)[
                ["hour_sin", "hour_cos", "day_sin", "day_cos"]
            ].values
        else:
            start_idx = len(df_cyc)
            hours = (np.arange(start_idx, start_idx + self.horizon)) % 24
            days = ((np.arange(start_idx, start_idx + self.horizon)) // 24) % 7
            future_cyc = np.column_stack(
                [
                    np.sin(2.0 * np.pi * hours / 24.0),
                    np.cos(2.0 * np.pi * hours / 24.0),
                    np.sin(2.0 * np.pi * days / 7.0),
                    np.cos(2.0 * np.pi * days / 7.0),
                ]
            )

        rows = [
            self._build_step_features(hist, future_cyc[h - 1], h, anchor)
            for h in range(1, self.horizon + 1)
        ]
        return pd.DataFrame(rows, columns=self._feature_columns()), anchor

    def predict_horizon(self, input_df: pd.DataFrame) -> Dict[float, np.ndarray]:
        """Predict multi-step quantile demand arrays {q: array(horizon)} from trailing history."""
        if not self.is_fitted:
            raise RuntimeError("QuantileLightGBMForecaster is not fitted.")

        X_fut, anchor = self.build_inference_features(input_df)
        raw_preds = np.column_stack(
            [anchor + self.models[q].predict(X_fut) for q in self.quantiles]
        )
        # Enforce non-crossing quantiles and non-negative demand.
        sorted_preds = np.maximum(np.sort(raw_preds, axis=1), 0.0)
        return {q: sorted_preds[:, idx] for idx, q in enumerate(self.quantiles)}

    def predict_rolling(
        self,
        full_df: pd.DataFrame,
        start_idx: int,
        step_hours: int = 24,
    ) -> pd.DataFrame:
        """Generate rolling out-of-sample quantile forecasts matching LSTM output format."""
        if not self.is_fitted:
            raise RuntimeError("QuantileLightGBMForecaster is not fitted.")

        rows = []
        n_total = len(full_df)
        curr_idx = start_idx
        while curr_idx + self.horizon <= n_total:
            history = full_df.iloc[:curr_idx]
            q_preds = self.predict_horizon(history)
            future = full_df.iloc[curr_idx : curr_idx + self.horizon]
            for h in range(self.horizon):
                ts = future["timestamp"].iloc[h] if "timestamp" in future.columns else curr_idx + h
                row = {
                    "timestamp": ts,
                    "actual_demand": float(future["demand_vcpu"].iloc[h]),
                    "horizon_step": h + 1,
                }
                for q in self.quantiles:
                    row[f"p{int(round(q * 100)):02d}"] = float(q_preds[q][h])
                rows.append(row)
            curr_idx += step_hours
        return pd.DataFrame(rows)
