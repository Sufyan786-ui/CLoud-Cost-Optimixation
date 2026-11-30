"""
Unit tests for QuantileLightGBMForecaster and TreeSHAP forecast explainability.
"""

import numpy as np
import pandas as pd
import pytest

from src.explainability import explain_lgbm_forecast
from src.forecasting import QuantileLightGBMForecaster


def _make_trending_seasonal_df(n_hours: int = 360) -> pd.DataFrame:
    ts = pd.date_range("2026-01-01", periods=n_hours, freq="1h")
    h = np.arange(n_hours, dtype=np.float64)
    demand = 50.0 + 0.12 * h + 15.0 * np.sin(2.0 * np.pi * h / 24.0)
    return pd.DataFrame({"timestamp": ts, "demand_vcpu": demand})


def test_quantile_lgbm_fit_predict_and_monotonic_quantiles():
    df = _make_trending_seasonal_df(360)
    train_df = df.iloc[:288]
    val_df = df.iloc[288:336]

    model = QuantileLightGBMForecaster(lookback=48, horizon=24, n_estimators=80)
    model.fit(train_df, val_df=val_df)
    assert model.is_fitted

    preds = model.predict_horizon(df.iloc[:336])
    assert set(preds.keys()) == {0.10, 0.50, 0.90}
    assert len(preds[0.50]) == 24
    assert np.all(preds[0.10] <= preds[0.50])
    assert np.all(preds[0.50] <= preds[0.90])
    # Trend-anchored LightGBM should predict above the training mean (~67) at hour 336 (~90+).
    assert np.mean(preds[0.50]) > 80.0


def test_quantile_lgbm_rolling_predictions_format():
    df = _make_trending_seasonal_df(384)
    model = QuantileLightGBMForecaster(lookback=48, horizon=24, n_estimators=60)
    model.fit(df.iloc[:312])

    rolling = model.predict_rolling(df, start_idx=312, step_hours=24)
    assert list(rolling.columns) == [
        "timestamp",
        "actual_demand",
        "horizon_step",
        "p10",
        "p50",
        "p90",
    ]
    assert len(rolling) == 72


def test_shap_explainer_returns_drivers_and_narrative():
    df = _make_trending_seasonal_df(360)
    model = QuantileLightGBMForecaster(lookback=48, horizon=24, n_estimators=60)
    model.fit(df.iloc[:312])

    explanation = explain_lgbm_forecast(model, df.iloc[:312], quantile=0.50, top_k=5)
    assert explanation.quantile == pytest.approx(0.50)
    assert explanation.base_anchor_vcpu > 0.0
    assert len(explanation.top_features) == 5
    assert len(explanation.grouped_drivers) >= 3
    assert "At quantile p50" in explanation.narrative
