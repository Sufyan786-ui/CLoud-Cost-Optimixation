"""
Forecasting package implementing probabilistic metrics and deep learning forecasters.
"""

from src.forecasting.metrics import (
    pinball_loss,
    mean_pinball_loss,
    crps_empirical,
    prediction_interval_coverage,
    prediction_interval_width,
    mae,
    rmse,
    wape,
    evaluate_quantile_forecasts,
)
from src.forecasting.lstm_forecaster import (
    QuantileLSTMNet,
    PinballLoss,
    SlidingWindowDataset,
    QuantileLSTMForecaster,
    create_cyclical_features,
)
from src.forecasting.quantile_lgbm import QuantileLightGBMForecaster

__all__ = [
    "pinball_loss",
    "mean_pinball_loss",
    "crps_empirical",
    "prediction_interval_coverage",
    "prediction_interval_width",
    "mae",
    "rmse",
    "wape",
    "evaluate_quantile_forecasts",
    "QuantileLSTMNet",
    "PinballLoss",
    "SlidingWindowDataset",
    "QuantileLSTMForecaster",
    "QuantileLightGBMForecaster",
    "create_cyclical_features",
]
