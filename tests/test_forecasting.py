"""
Unit tests for forecasting metrics and 2-layer Quantile LSTM model.
"""

import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch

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
    create_cyclical_features,
    SlidingWindowDataset,
    PinballLoss,
    QuantileLSTMNet,
    QuantileLSTMForecaster,
)


# ==============================================================================
# 1. Metrics Tests
# ==============================================================================

def test_pinball_loss_symmetry_at_median():
    """At q = 0.5, pinball loss is exactly 0.5 * MAE."""
    y_true = np.array([10.0, 20.0, 30.0])
    y_pred = np.array([12.0, 18.0, 35.0])
    
    loss_q50 = pinball_loss(y_true, y_pred, quantile=0.5)
    mae_val = mae(y_true, y_pred)
    assert np.isclose(loss_q50, 0.5 * mae_val)


def test_pinball_loss_asymmetry():
    """Under-predicting at q=0.9 should penalize more heavily than over-predicting."""
    y_true = np.array([100.0])
    y_under = np.array([80.0])  # diff = +20
    y_over = np.array([120.0])  # diff = -20

    loss_under = pinball_loss(y_true, y_under, quantile=0.9)
    loss_over = pinball_loss(y_true, y_over, quantile=0.9)

    assert loss_under > loss_over
    assert np.isclose(loss_under, 0.9 * 20.0)
    assert np.isclose(loss_over, 0.1 * 20.0)


def test_metrics_interval_coverage_and_width():
    y_true = np.array([10.0, 20.0, 30.0, 40.0])
    y_lower = np.array([8.0, 15.0, 25.0, 45.0])   # 3 inside, 1 outside
    y_upper = np.array([12.0, 25.0, 35.0, 50.0])

    coverage = prediction_interval_coverage(y_true, y_lower, y_upper)
    width = prediction_interval_width(y_lower, y_upper)

    assert coverage == 0.75
    assert np.isclose(width, np.mean([4.0, 10.0, 10.0, 5.0]))


def test_standard_metrics_mae_rmse_wape():
    y_true = np.array([10.0, 20.0, 30.0])
    y_pred = np.array([12.0, 16.0, 30.0])

    assert np.isclose(mae(y_true, y_pred), 2.0)
    assert np.isclose(rmse(y_true, y_pred), np.sqrt((4 + 16 + 0) / 3))
    assert np.isclose(wape(y_true, y_pred), 6.0 / 60.0)


def test_evaluate_quantile_forecasts_summary():
    y_true = np.array([50.0, 60.0, 70.0])
    q_preds = {
        0.1: np.array([45.0, 55.0, 65.0]),
        0.5: np.array([51.0, 59.0, 72.0]),
        0.9: np.array([55.0, 65.0, 75.0]),
    }
    summary = evaluate_quantile_forecasts(y_true, q_preds)
    assert "mean_pinball_loss" in summary
    assert "crps" in summary
    assert "picp_coverage" in summary
    assert "median_mae" in summary


# ==============================================================================
# 2. Data Preprocessing & Sequence Dataset Tests
# ==============================================================================

def test_cyclical_features_creation():
    dates = pd.date_range("2026-01-01", periods=48, freq="h")
    df = pd.DataFrame({"timestamp": dates, "demand_vcpu": np.random.uniform(50, 100, 48)})
    df_cyc = create_cyclical_features(df)

    for col in ["hour_sin", "hour_cos", "day_sin", "day_cos"]:
        assert col in df_cyc.columns
        assert df_cyc[col].min() >= -1.0
        assert df_cyc[col].max() <= 1.0


def test_sliding_window_dataset_shapes():
    n_total = 100
    n_feats = 5
    lookback = 24
    horizon = 12

    feats = np.random.randn(n_total, n_feats).astype(np.float32)
    targets = np.random.randn(n_total).astype(np.float32)

    ds = SlidingWindowDataset(feats, targets, lookback=lookback, horizon=horizon)
    expected_samples = n_total - lookback - horizon + 1

    assert len(ds) == expected_samples
    x_sample, y_sample = ds[0]
    assert x_sample.shape == (lookback, n_feats)
    assert y_sample.shape == (horizon,)


# ==============================================================================
# 3. Model Architecture & Training Tests
# ==============================================================================

def test_quantile_lstm_net_forward_shape():
    batch_size = 4
    lookback = 36
    in_features = 5
    horizon = 12
    quantiles = [0.1, 0.5, 0.9]

    net = QuantileLSTMNet(
        input_size=in_features,
        hidden_size_1=32,
        hidden_size_2=16,
        horizon=horizon,
        quantiles=quantiles,
        dropout=0.1
    )

    dummy_x = torch.randn(batch_size, lookback, in_features)
    out = net(dummy_x)

    assert out.shape == (batch_size, horizon, len(quantiles))


def test_pinball_loss_module_differentiability():
    quantiles = [0.1, 0.5, 0.9]
    criterion = PinballLoss(quantiles)

    y_pred = torch.randn(8, 12, 3, requires_grad=True)
    y_true = torch.randn(8, 12)

    loss = criterion(y_pred, y_true)
    assert loss.dim() == 0  # scalar
    assert loss.item() >= 0.0

    loss.backward()
    assert y_pred.grad is not None
    assert torch.isfinite(y_pred.grad).all()


def test_quantile_lstm_forecaster_fit_and_predict_flow():
    # Construct synthetic 120-hour workload
    np.random.seed(42)
    timestamps = pd.date_range("2026-01-01", periods=120, freq="h")
    demands = 50.0 + 10.0 * np.sin(np.arange(120) * 2 * np.pi / 24) + np.random.normal(0, 2, 120)
    df = pd.DataFrame({"timestamp": timestamps, "demand_vcpu": demands})

    train_df = df.iloc[:80]
    val_df = df.iloc[80:]

    forecaster = QuantileLSTMForecaster(
        lookback=24,
        horizon=6,
        quantiles=[0.10, 0.50, 0.90],
        hidden_size_1=16,
        hidden_size_2=8,
        batch_size=16,
        seed=42,
        device="cpu"
    )

    history = forecaster.fit(train_df, val_df, epochs=3, patience=2, verbose=False)
    assert "train_loss" in history
    assert len(history["train_loss"]) > 0

    # Test single horizon forecast
    preds = forecaster.predict_horizon(train_df)
    assert set(preds.keys()) == {0.10, 0.50, 0.90}
    assert len(preds[0.50]) == 6

    # Test monotonicity guarantee (p10 <= p50 <= p90)
    p10 = preds[0.10]
    p50 = preds[0.50]
    p90 = preds[0.90]
    assert np.all(p10 <= p50 + 1e-5)
    assert np.all(p50 <= p90 + 1e-5)

    # Test rolling predictions
    rolling_df = forecaster.predict_rolling(df, start_idx=80, step_hours=6)
    assert not rolling_df.empty
    assert "p10" in rolling_df.columns
    assert "p50" in rolling_df.columns
    assert "p90" in rolling_df.columns
    assert "actual_demand" in rolling_df.columns

    # Test save and load
    with tempfile.TemporaryDirectory() as tmpdir:
        save_path = Path(tmpdir) / "test_lstm.pt"
        forecaster.save(save_path)
        assert save_path.exists()

        loaded_forecaster = QuantileLSTMForecaster.load(save_path, device="cpu")
        loaded_preds = loaded_forecaster.predict_horizon(train_df)
        np.testing.assert_allclose(preds[0.50], loaded_preds[0.50], rtol=1e-4)
