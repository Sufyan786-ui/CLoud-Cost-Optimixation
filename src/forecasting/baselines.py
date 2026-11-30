"""
Module: baselines
Purpose: Classical benchmark forecasters (Naive, Moving Average, Seasonal Naive)
         with empirical residual quantile intervals for uncertainty benchmarking.
"""

from typing import Dict, List, Optional, Sequence, Union
import numpy as np
import pandas as pd


class NaiveForecaster:
    """
    Naive (last-value) forecaster.
    Predicts: y_{t+h} = y_t
    Computes empirical quantiles from training residuals.
    """
    def __init__(
        self,
        horizon: int = 24,
        quantiles: Sequence[float] = (0.10, 0.50, 0.90)
    ):
        self.horizon = horizon
        self.quantiles = sorted(list(quantiles))
        self.residual_quantiles: Dict[float, float] = {}
        self.is_fitted = False

    def fit(self, train_df: pd.DataFrame) -> "NaiveForecaster":
        demands = train_df["demand_vcpu"].values
        # 1-step naive residuals: y_t - y_{t-1}
        residuals = demands[1:] - demands[:-1]
        for q in self.quantiles:
            self.residual_quantiles[q] = float(np.percentile(residuals, q * 100))
        self.is_fitted = True
        return self

    def predict_horizon(self, input_df: pd.DataFrame) -> Dict[float, np.ndarray]:
        if not self.is_fitted:
            raise RuntimeError("Forecaster is not fitted.")
        last_val = float(input_df["demand_vcpu"].iloc[-1])
        preds: Dict[float, np.ndarray] = {}
        for q in self.quantiles:
            offset = self.residual_quantiles.get(q, 0.0)
            preds[q] = np.maximum(np.full(self.horizon, last_val + offset), 0.0)
        return preds

    def predict_rolling(
        self,
        full_df: pd.DataFrame,
        start_idx: int,
        step_hours: int = 24
    ) -> pd.DataFrame:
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
                    "horizon_step": h + 1
                }
                for q in self.quantiles:
                    row[f"p{int(q*100):02d}"] = float(q_preds[q][h])
                rows.append(row)
            curr_idx += step_hours
        return pd.DataFrame(rows)


class MovingAverageForecaster:
    """
    Rolling moving average forecaster.
    Predicts: mean of past W hours.
    """
    def __init__(
        self,
        window: int = 24,
        horizon: int = 24,
        quantiles: Sequence[float] = (0.10, 0.50, 0.90)
    ):
        self.window = window
        self.horizon = horizon
        self.quantiles = sorted(list(quantiles))
        self.residual_quantiles: Dict[float, float] = {}
        self.is_fitted = False

    def fit(self, train_df: pd.DataFrame) -> "MovingAverageForecaster":
        demands = train_df["demand_vcpu"].values
        rolling_means = pd.Series(demands).rolling(window=self.window).mean().dropna().values
        actuals = demands[self.window - 1 :]
        residuals = actuals - rolling_means
        for q in self.quantiles:
            self.residual_quantiles[q] = float(np.percentile(residuals, q * 100))
        self.is_fitted = True
        return self

    def predict_horizon(self, input_df: pd.DataFrame) -> Dict[float, np.ndarray]:
        if not self.is_fitted:
            raise RuntimeError("Forecaster is not fitted.")
        recent_mean = float(input_df["demand_vcpu"].iloc[-self.window:].mean())
        preds: Dict[float, np.ndarray] = {}
        for q in self.quantiles:
            offset = self.residual_quantiles.get(q, 0.0)
            preds[q] = np.maximum(np.full(self.horizon, recent_mean + offset), 0.0)
        return preds

    def predict_rolling(
        self,
        full_df: pd.DataFrame,
        start_idx: int,
        step_hours: int = 24
    ) -> pd.DataFrame:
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
                    "horizon_step": h + 1
                }
                for q in self.quantiles:
                    row[f"p{int(q*100):02d}"] = float(q_preds[q][h])
                rows.append(row)
            curr_idx += step_hours
        return pd.DataFrame(rows)


class SeasonalNaiveForecaster:
    """
    Seasonal Naive forecaster.
    Repeats the value from season_period hours ago (e.g. 24h for diurnal rhythm).
    """
    def __init__(
        self,
        season_period: int = 24,
        horizon: int = 24,
        quantiles: Sequence[float] = (0.10, 0.50, 0.90)
    ):
        self.season_period = season_period
        self.horizon = horizon
        self.quantiles = sorted(list(quantiles))
        self.residual_quantiles: Dict[float, float] = {}
        self.is_fitted = False

    def fit(self, train_df: pd.DataFrame) -> "SeasonalNaiveForecaster":
        demands = train_df["demand_vcpu"].values
        if len(demands) <= self.season_period:
            residuals = np.zeros(1)
        else:
            residuals = demands[self.season_period:] - demands[:-self.season_period]
        for q in self.quantiles:
            self.residual_quantiles[q] = float(np.percentile(residuals, q * 100))
        self.is_fitted = True
        return self

    def predict_horizon(self, input_df: pd.DataFrame) -> Dict[float, np.ndarray]:
        if not self.is_fitted:
            raise RuntimeError("Forecaster is not fitted.")
        # Take the most recent season_period hours and tile across horizon
        past_season = input_df["demand_vcpu"].iloc[-self.season_period:].values
        tiled = np.tile(past_season, int(np.ceil(self.horizon / self.season_period)))[:self.horizon]

        preds: Dict[float, np.ndarray] = {}
        for q in self.quantiles:
            offset = self.residual_quantiles.get(q, 0.0)
            preds[q] = np.maximum(tiled + offset, 0.0)
        return preds

    def predict_rolling(
        self,
        full_df: pd.DataFrame,
        start_idx: int,
        step_hours: int = 24
    ) -> pd.DataFrame:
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
                    "horizon_step": h + 1
                }
                for q in self.quantiles:
                    row[f"p{int(q*100):02d}"] = float(q_preds[q][h])
                rows.append(row)
            curr_idx += step_hours
        return pd.DataFrame(rows)
