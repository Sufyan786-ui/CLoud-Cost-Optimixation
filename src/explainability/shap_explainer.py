"""
Module: shap_explainer
Purpose: SHAP value explanations for demand forecast drivers (trend, seasonality,
         volatility, and lag inertia) powering explainable FinOps recommendations.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
import shap

from src.forecasting.quantile_lgbm import QuantileLightGBMForecaster

FEATURE_CATEGORY_MAP: Dict[str, str] = {
    "horizon_step": "Forecast Horizon Uncertainty",
    "last_minus_anchor": "Recent Demand Momentum",
    "mean24_minus_mean72": "Multi-Day Trend Shift",
    "rolling_std_24h": "Workload Volatility / Burstiness",
    "trend_slope_24h": "Short-Term Trend Slope",
    "trend_slope_72h": "Multi-Day Growth Trend",
    "lag_1h_diff": "Short-Term Momentum",
    "lag_24h_diff": "Day-over-Day Change",
    "same_hour_yesterday_offset": "Daily Seasonality Anchor",
    "same_hour_last_week_offset": "Weekly Seasonality Anchor",
    "target_hour_sin": "Diurnal Cycle (Time of Day)",
    "target_hour_cos": "Diurnal Cycle (Time of Day)",
    "target_day_sin": "Weekly Cycle (Day of Week)",
    "target_day_cos": "Weekly Cycle (Day of Week)",
}


class FeatureContribution(BaseModel):
    """SHAP importance summary for a single feature or grouped FinOps driver."""

    feature: str
    category: str
    mean_abs_shap: float
    mean_signed_shap: float
    direction: str


class ForecastExplanation(BaseModel):
    """Structured SHAP explanation for a forecasted demand horizon."""

    quantile: float
    base_anchor_vcpu: float
    expected_residual_vcpu: float
    top_features: List[FeatureContribution] = Field(default_factory=list)
    grouped_drivers: List[FeatureContribution] = Field(default_factory=list)
    narrative: str


def explain_lgbm_forecast(
    forecaster: QuantileLightGBMForecaster,
    input_df: pd.DataFrame,
    quantile: float = 0.50,
    top_k: int = 5,
) -> ForecastExplanation:
    """
    Compute TreeSHAP attributions for a fitted QuantileLightGBMForecaster over the
    forecast horizon produced from `input_df`.
    """
    if not forecaster.is_fitted:
        raise RuntimeError("QuantileLightGBMForecaster must be fitted before explaining.")

    target_q = min(forecaster.quantiles, key=lambda q: abs(q - quantile))
    model = forecaster.models[target_q]
    X_fut, anchor = forecaster.build_inference_features(input_df)

    explainer = shap.TreeExplainer(model)
    raw_shap = explainer.shap_values(X_fut)
    if isinstance(raw_shap, list):
        shap_arr = np.asarray(raw_shap[0], dtype=np.float64)
    else:
        shap_arr = np.asarray(raw_shap, dtype=np.float64)

    expected_val = explainer.expected_value
    if isinstance(expected_val, (list, np.ndarray)):
        base_residual = float(np.asarray(expected_val).ravel()[0])
    else:
        base_residual = float(expected_val)

    feature_contribs: List[FeatureContribution] = []
    for idx, col in enumerate(X_fut.columns):
        col_vals = shap_arr[:, idx]
        abs_mean = float(np.mean(np.abs(col_vals)))
        signed_mean = float(np.mean(col_vals))
        direction = "upward" if signed_mean >= 0.0 else "downward"
        feature_contribs.append(
            FeatureContribution(
                feature=col,
                category=FEATURE_CATEGORY_MAP.get(col, "Other"),
                mean_abs_shap=round(abs_mean, 4),
                mean_signed_shap=round(signed_mean, 4),
                direction=direction,
            )
        )

    feature_contribs.sort(key=lambda c: c.mean_abs_shap, reverse=True)

    # Group cyclical pairs (e.g. sin/cos) and related drivers for clean UI cards.
    grouped_abs: Dict[str, float] = {}
    grouped_signed: Dict[str, float] = {}
    for c in feature_contribs:
        grouped_abs[c.category] = grouped_abs.get(c.category, 0.0) + c.mean_abs_shap
        grouped_signed[c.category] = grouped_signed.get(c.category, 0.0) + c.mean_signed_shap

    grouped_list = [
        FeatureContribution(
            feature=cat,
            category=cat,
            mean_abs_shap=round(abs_v, 4),
            mean_signed_shap=round(grouped_signed[cat], 4),
            direction="upward" if grouped_signed[cat] >= 0.0 else "downward",
        )
        for cat, abs_v in sorted(grouped_abs.items(), key=lambda kv: -kv[1])
    ]

    top_drivers = grouped_list[:3]
    if top_drivers:
        driver_parts = [
            f"{d.category} ({'+' if d.mean_signed_shap >= 0 else ''}{d.mean_signed_shap:.2f} vCPUs avg impact)"
            for d in top_drivers
        ]
        narrative = (
            f"At quantile p{int(round(target_q * 100))}, demand predictions around the "
            f"{anchor:.1f} vCPU baseline are primarily shaped by: " + "; ".join(driver_parts) + "."
        )
    else:
        narrative = f"Baseline forecast centered at {anchor:.1f} vCPUs."

    return ForecastExplanation(
        quantile=target_q,
        base_anchor_vcpu=round(anchor, 2),
        expected_residual_vcpu=round(base_residual, 4),
        top_features=feature_contribs[:top_k],
        grouped_drivers=grouped_list[:top_k],
        narrative=narrative,
    )
