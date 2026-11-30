"""
Script: train_all_traces.py
Purpose: Trains the 2-layer Quantile LSTM forecaster on each of the 5 benchmark workload traces
         (Azure Seasonal, Flat, Growing, Bursty, and Alibaba Bursty).
         Evaluates out-of-sample probabilistic metrics on the held-out 1-week test set
         and saves trained checkpoints to models/forecasting/.
"""

import json
import logging
from pathlib import Path
import numpy as np
import pandas as pd

from src.forecasting.lstm_forecaster import QuantileLSTMForecaster
from src.forecasting.metrics import evaluate_quantile_forecasts

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "processed" / "workload_traces"
MODELS_DIR = PROJECT_ROOT / "models" / "forecasting"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# 720-hour (30-day) time split definitions
TRAIN_HOURS = 504  # Days 1 - 21
VAL_HOURS = 48     # Days 22 - 23 (indices 504:552)
TEST_HOURS = 168   # Days 24 - 30 (indices 552:720, 1 full week for simulation)


def train_and_evaluate_trace(
    trace_path: Path,
    epochs: int = 40,
    lookback: int = 72,
    horizon: int = 24
) -> dict:
    trace_name = trace_path.stem
    logger.info(f"========== Training Quantile LSTM on {trace_name} ==========")
    
    df = pd.read_csv(trace_path)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])

    total_len = len(df)
    train_end = min(TRAIN_HOURS, total_len - VAL_HOURS - TEST_HOURS)
    val_end = train_end + VAL_HOURS

    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()

    logger.info(
        f"Data split: Train={len(train_df)}h, Val={len(val_df)}h, Test={len(test_df)}h"
    )

    forecaster = QuantileLSTMForecaster(
        lookback=lookback,
        horizon=horizon,
        quantiles=(0.10, 0.50, 0.90),
        hidden_size_1=64,
        hidden_size_2=32,
        dropout=0.2,
        learning_rate=1e-3,
        batch_size=32,
        seed=42
    )

    # Fit model with early stopping
    history = forecaster.fit(
        train_df=train_df,
        val_df=val_df,
        epochs=epochs,
        patience=8,
        verbose=False
    )

    # Save model checkpoint
    model_save_path = MODELS_DIR / f"lstm_{trace_name}.pt"
    forecaster.save(model_save_path)

    # Evaluate rolling forecasts across test period (1-week held-out)
    rolling_preds = forecaster.predict_rolling(df, start_idx=val_end, step_hours=horizon)

    y_true = rolling_preds["actual_demand"].values
    q_preds = {
        0.10: rolling_preds["p10"].values,
        0.50: rolling_preds["p50"].values,
        0.90: rolling_preds["p90"].values,
    }

    metrics = evaluate_quantile_forecasts(y_true, q_preds)
    metrics["trace"] = trace_name
    metrics["test_samples"] = len(rolling_preds)
    metrics["final_train_loss"] = float(history["train_loss"][-1])
    metrics["best_val_loss"] = float(min(history["val_loss"])) if history["val_loss"] else None

    logger.info(
        f"[{trace_name}] CRPS: {metrics['crps']:.3f} | PICP (Coverage): {metrics['picp_coverage']*100:.1f}% | "
        f"Median MAE: {metrics['median_mae']:.2f} vCPUs | WAPE: {metrics['median_wape']*100:.2f}%"
    )

    # Save rolling test predictions to CSV
    pred_out_path = MODELS_DIR / f"preds_lstm_{trace_name}.csv"
    rolling_preds.to_csv(pred_out_path, index=False)

    return metrics


def main():
    trace_files = sorted(list(DATA_DIR.glob("*.csv")))
    if not trace_files:
        logger.error(f"No workload traces found in {DATA_DIR}")
        return

    all_metrics = []
    for tf in trace_files:
        res = train_and_evaluate_trace(tf, epochs=35)
        all_metrics.append(res)

    summary_df = pd.DataFrame(all_metrics)
    summary_path = MODELS_DIR / "lstm_benchmark_summary.csv"
    summary_df.to_csv(summary_path, index=False)
    logger.info(f"\nSaved benchmark evaluation summary to {summary_path}\n")

    # Display clean table
    display_cols = ["trace", "crps", "picp_coverage", "mpiw_width", "median_mae", "median_wape"]
    print("\n" + "="*80)
    print("QUANTILE LSTM 2-LAYER BENCHMARK RESULTS")
    print("="*80)
    print(summary_df[[c for c in display_cols if c in summary_df.columns]].to_string(index=False))
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
