"""
Module: metrics
Purpose: Evaluation metrics for probabilistic and point forecasting:
         Pinball (Quantile) loss, Continuous Ranked Probability Score (CRPS),
         Prediction Interval Coverage Probability (PICP), Mean Prediction Interval Width (MPIW),
         MAE, RMSE, and WAPE.
"""

from typing import Dict, Union, Iterable
import numpy as np


def pinball_loss(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    quantile: float
) -> float:
    """
    Computes pinball (quantile) loss for a specific quantile q in (0, 1).
    
    L_q(y, y_hat) = max(q * (y - y_hat), (1 - q) * (y_hat - y))
    """
    if not (0.0 < quantile < 1.0):
        raise ValueError(f"Quantile must be strictly in (0, 1), got {quantile}")

    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    diff = y_t - y_p
    loss = np.maximum(quantile * diff, (quantile - 1.0) * diff)
    return float(np.mean(loss))


def mean_pinball_loss(
    y_true: np.ndarray,
    quantile_predictions: Dict[float, np.ndarray]
) -> float:
    """
    Computes average pinball loss across multiple predicted quantiles.
    """
    if not quantile_predictions:
        raise ValueError("quantile_predictions cannot be empty.")
    
    losses = [
        pinball_loss(y_true, preds, q)
        for q, preds in quantile_predictions.items()
    ]
    return float(np.mean(losses))


def crps_empirical(
    y_true: np.ndarray,
    quantile_predictions: Dict[float, np.ndarray]
) -> float:
    """
    Computes empirical approximation of the Continuous Ranked Probability Score (CRPS)
    from a set of quantile forecasts.
    
    CRPS ≈ (2 / K) * sum_{k=1}^K PinballLoss(y, y_hat_{q_k}, q_k)
    """
    return float(2.0 * mean_pinball_loss(y_true, quantile_predictions))


def prediction_interval_coverage(
    y_true: np.ndarray,
    y_lower: np.ndarray,
    y_upper: np.ndarray
) -> float:
    """
    Prediction Interval Coverage Probability (PICP).
    Computes the fraction of true observations that fall within [y_lower, y_upper].
    """
    y_t = np.asarray(y_true, dtype=np.float64)
    y_l = np.asarray(y_lower, dtype=np.float64)
    y_u = np.asarray(y_upper, dtype=np.float64)

    inside = (y_t >= y_l) & (y_t <= y_u)
    return float(np.mean(inside))


def prediction_interval_width(
    y_lower: np.ndarray,
    y_upper: np.ndarray
) -> float:
    """
    Mean Prediction Interval Width (MPIW).
    Measures the sharpness / sharpness of the prediction intervals.
    """
    y_l = np.asarray(y_lower, dtype=np.float64)
    y_u = np.asarray(y_upper, dtype=np.float64)
    return float(np.mean(y_u - y_l))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    return float(np.mean(np.abs(y_t - y_p)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    return float(np.sqrt(np.mean((y_t - y_p) ** 2)))


def wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Weighted Absolute Percentage Error (WAPE).
    WAPE = sum(|y_true - y_pred|) / sum(|y_true|)
    Avoids division by zero that plagues MAPE with zero/low demands.
    """
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    denom = np.sum(np.abs(y_t))
    if denom == 0:
        return 0.0 if np.all(y_p == 0) else float("inf")
    return float(np.sum(np.abs(y_t - y_p)) / denom)


def evaluate_quantile_forecasts(
    y_true: np.ndarray,
    quantile_predictions: Dict[float, np.ndarray],
    lower_quantile: float = 0.10,
    median_quantile: float = 0.50,
    upper_quantile: float = 0.90
) -> Dict[str, float]:
    """
    Computes a comprehensive evaluation dictionary for probabilistic forecasting.
    """
    results: Dict[str, float] = {}

    for q, pred in quantile_predictions.items():
        results[f"pinball_loss_q{int(q*100):02d}"] = pinball_loss(y_true, pred, q)

    results["mean_pinball_loss"] = mean_pinball_loss(y_true, quantile_predictions)
    results["crps"] = crps_empirical(y_true, quantile_predictions)

    if lower_quantile in quantile_predictions and upper_quantile in quantile_predictions:
        y_l = quantile_predictions[lower_quantile]
        y_u = quantile_predictions[upper_quantile]
        results["picp_coverage"] = prediction_interval_coverage(y_true, y_l, y_u)
        results["mpiw_width"] = prediction_interval_width(y_l, y_u)

    if median_quantile in quantile_predictions:
        y_med = quantile_predictions[median_quantile]
        results["median_mae"] = mae(y_true, y_med)
        results["median_rmse"] = rmse(y_true, y_med)
        results["median_wape"] = wape(y_true, y_med)

    return results
