"""Explainability package providing SHAP-based feature importance for commitment recommendations."""

from src.explainability.shap_explainer import (
    FeatureContribution,
    ForecastExplanation,
    explain_lgbm_forecast,
)

__all__ = [
    "FeatureContribution",
    "ForecastExplanation",
    "explain_lgbm_forecast",
]
