"""
Module: routes
Purpose: API route handlers for /workload, /pricing, /forecast, /optimize,
         /replay, /rightsizing, and /multicloud endpoints.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from fastapi import APIRouter, HTTPException, Query
import numpy as np
import pandas as pd

from src.explainability.shap_explainer import ForecastExplanation, explain_lgbm_forecast
from src.forecasting.metrics import evaluate_quantile_forecasts
from src.forecasting.quantile_lgbm import QuantileLightGBMForecaster
from src.optimizer.commitment_optimizer import (
    OptimizationRecommendation,
    optimize_commitment,
    optimize_portfolio_lp,
)
from src.optimizer.multi_cloud import MultiCloudReport, compare_clouds
from src.optimizer.rightsizing import RightsizingReport, analyze_fleet_rightsizing
from src.optimizer.spot_risk import assess_spot_allocation
from src.pricing.catalog import FamilyCategory, InstancePricing, PricingCatalog, ProviderName
from src.pricing.live_sync import refresh_all_prices
from src.simulator.billing_replay import replay_with_instance
from src.simulator.policies import (
    PolicyDecision,
    all_ondemand_policy,
    hindsight_oracle_policy,
    lookback_policy,
    point_forecast_policy,
)

from src.api.schemas import (
    CurrentBaselineSummary,
    ForecastModelType,
    ForecastPoint,
    ForecastRequest,
    ForecastResponse,
    HealthResponse,
    MultiCloudRequest,
    OptimizeRequest,
    OptimizeResponse,
    PolicyComparisonItem,
    PresetTraceInfo,
    ReplayRequest,
    ReplayResponse,
    RightsizingRequest,
    WorkloadPayloadResponse,
    WorkloadSeriesPoint,
    WorkloadUploadRequest,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRACES_DIR = PROJECT_ROOT / "data" / "processed" / "workload_traces"
FORECASTS_DIR = PROJECT_ROOT / "models" / "forecasting"
RAW_DIR = PROJECT_ROOT / "data" / "raw"

router = APIRouter(prefix="/api", tags=["Cloud Cost Optimization"])


def _list_preset_paths() -> List[Path]:
    return sorted(TRACES_DIR.glob("*.csv"))


def _resolve_workload_df(
    trace_name: Optional[str],
    demand_series: Optional[List[float]],
    timestamps: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, str, str]:
    """Load either a custom series payload or a named preset trace CSV."""
    if demand_series is not None:
        if len(demand_series) < 96:
            raise HTTPException(
                status_code=400,
                detail="demand_series must contain at least 96 hourly points (4 days).",
            )
        if any(v < 0.0 for v in demand_series):
            raise HTTPException(status_code=400, detail="demand_series cannot contain negative values.")
        if timestamps and len(timestamps) == len(demand_series):
            ts = pd.to_datetime(timestamps)
        else:
            ts = pd.date_range("2026-01-01", periods=len(demand_series), freq="1h")
        df = pd.DataFrame({"timestamp": ts, "demand_vcpu": np.asarray(demand_series, dtype=np.float64)})
        return df, (trace_name or "custom_upload"), "custom"

    name = trace_name or "azure_seasonal"
    trace_path = TRACES_DIR / f"{name}.csv"
    if not trace_path.exists():
        available = [p.stem for p in _list_preset_paths()]
        raise HTTPException(
            status_code=404,
            detail=f"Preset trace '{name}' not found. Available: {available}",
        )
    df = pd.read_csv(trace_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    wtype = str(df["workload_type"].iloc[0]) if "workload_type" in df.columns else name
    return df, name, wtype


def _run_forecast_pipeline(
    df: pd.DataFrame,
    trace_name: str,
    model_type: ForecastModelType,
    test_hours: int,
) -> Tuple[pd.DataFrame, Dict[str, float], Optional[ForecastExplanation], np.ndarray]:
    """
    Generate held-out probabilistic forecasts (p10, p50, p90), forecasting metrics,
    and optional TreeSHAP explanation without future data leakage.
    """
    if len(df) <= test_hours + 48:
        test_hours = max(24, len(df) // 4)

    split_idx = len(df) - test_hours
    history_df = df.iloc[:split_idx].copy()
    hist_demand = history_df["demand_vcpu"].values

    lstm_csv = FORECASTS_DIR / f"preds_lstm_{trace_name}.csv"
    if model_type == "lstm" and lstm_csv.exists() and len(df) >= test_hours:
        fc_df = pd.read_csv(lstm_csv).tail(test_hours).reset_index(drop=True)
        explanation = None
    else:
        val_len = min(48, max(0, len(history_df) - 120))
        train_df = history_df.iloc[: len(history_df) - val_len] if val_len >= 48 else history_df
        val_df = history_df.iloc[len(history_df) - val_len :] if val_len >= 48 else None

        lgbm = QuantileLightGBMForecaster(lookback=min(72, len(train_df) // 3), horizon=24)
        lgbm.fit(train_df, val_df=val_df)
        fc_df = lgbm.predict_rolling(df, start_idx=split_idx, step_hours=24)
        explanation = explain_lgbm_forecast(lgbm, history_df, quantile=0.50, top_k=5)

    y_true = fc_df["actual_demand"].values
    q_map = {
        0.10: fc_df["p10"].values,
        0.50: fc_df["p50"].values,
        0.90: fc_df["p90"].values,
    }
    raw_metrics = evaluate_quantile_forecasts(y_true, q_map)
    clean_metrics = {k: round(float(v), 4) for k, v in raw_metrics.items()}
    return fc_df, clean_metrics, explanation, hist_demand


def _apply_enterprise_discount(instance: InstancePricing, discount_pct: float) -> InstancePricing:
    """Scale public cloud rates by an organization's negotiated enterprise discount %."""
    if discount_pct <= 0.0:
        return instance
    factor = 1.0 - (discount_pct / 100.0)
    return InstancePricing(
        **{
            **instance.model_dump(),
            "on_demand_hr": round(instance.on_demand_hr * factor, 6),
            "commit_1yr_hr": round(instance.commit_1yr_hr * factor, 6),
            "commit_3yr_hr": round(instance.commit_3yr_hr * factor, 6),
            "spot_avg_hr": round(instance.spot_avg_hr * factor, 6),
        }
    )


def _get_instance_or_404(
    catalog: PricingCatalog,
    provider: ProviderName,
    instance_type: str,
) -> InstancePricing:
    try:
        return catalog.get_instance(provider=provider, instance_type=instance_type)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


def _to_forecast_points(fc_df: pd.DataFrame) -> List[ForecastPoint]:
    return [
        ForecastPoint(
            timestamp=str(row["timestamp"]),
            actual_demand=round(float(row["actual_demand"]), 2),
            horizon_step=int(row["horizon_step"]),
            p10=round(float(row["p10"]), 2),
            p50=round(float(row["p50"]), 2),
            p90=round(float(row["p90"]), 2),
        )
        for _, row in fc_df.iterrows()
    ]


@router.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    catalog = PricingCatalog.load_snapshot()
    return HealthResponse(
        status="ok",
        version="1.0.0",
        pricing_skus=len(catalog),
        available_presets=[p.stem for p in _list_preset_paths()],
    )


@router.get("/pricing/catalog", response_model=List[InstancePricing])
def get_pricing_catalog(
    provider: Optional[ProviderName] = Query(default=None),
    family_category: Optional[FamilyCategory] = Query(default=None),
) -> List[InstancePricing]:
    catalog = PricingCatalog.load_snapshot()
    return catalog.list_instances(provider=provider, family_category=family_category)


@router.post("/pricing/refresh")
def refresh_pricing_snapshot() -> Dict[str, int]:
    """Trigger live multi-cloud pricing sync across AWS, Azure, and GCP."""
    return refresh_all_prices(save=True)


@router.get("/workload/presets", response_model=List[PresetTraceInfo])
def list_workload_presets() -> List[PresetTraceInfo]:
    presets: List[PresetTraceInfo] = []
    for path in _list_preset_paths():
        df = pd.read_csv(path)
        presets.append(
            PresetTraceInfo(
                trace_name=path.stem,
                workload_type=str(df["workload_type"].iloc[0]) if "workload_type" in df.columns else path.stem,
                hours=len(df),
                min_vcpu=round(float(df["demand_vcpu"].min()), 2),
                mean_vcpu=round(float(df["demand_vcpu"].mean()), 2),
                max_vcpu=round(float(df["demand_vcpu"].max()), 2),
                start_timestamp=str(df["timestamp"].iloc[0]),
                end_timestamp=str(df["timestamp"].iloc[-1]),
            )
        )
    return presets


@router.get("/workload/presets/{trace_name}", response_model=WorkloadPayloadResponse)
def get_workload_preset(trace_name: str) -> WorkloadPayloadResponse:
    df, name, wtype = _resolve_workload_df(trace_name, None)
    return WorkloadPayloadResponse(
        trace_name=name,
        workload_type=wtype,
        hours=len(df),
        min_vcpu=round(float(df["demand_vcpu"].min()), 2),
        mean_vcpu=round(float(df["demand_vcpu"].mean()), 2),
        max_vcpu=round(float(df["demand_vcpu"].max()), 2),
        points=[
            WorkloadSeriesPoint(timestamp=str(r["timestamp"]), demand_vcpu=round(float(r["demand_vcpu"]), 2))
            for _, r in df.iterrows()
        ],
    )


@router.post("/workload/upload", response_model=WorkloadPayloadResponse)
def upload_workload_csv(req: WorkloadUploadRequest) -> WorkloadPayloadResponse:
    """Parse and validate a user-uploaded CSV containing at least `demand_vcpu`."""
    try:
        df = pd.read_csv(io.StringIO(req.csv_content))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid CSV content: {exc}") from exc

    if "demand_vcpu" not in df.columns:
        raise HTTPException(status_code=400, detail="CSV must include a 'demand_vcpu' column.")
    if len(df) < 96:
        raise HTTPException(status_code=400, detail="Uploaded CSV must contain at least 96 hourly rows.")

    df["demand_vcpu"] = pd.to_numeric(df["demand_vcpu"], errors="coerce")
    if df["demand_vcpu"].isna().any() or (df["demand_vcpu"] < 0).any():
        raise HTTPException(status_code=400, detail="'demand_vcpu' must contain non-negative numeric values.")

    if "timestamp" not in df.columns:
        df["timestamp"] = pd.date_range("2026-01-01", periods=len(df), freq="1h").astype(str)

    has_cost = "current_cost_usd" in df.columns
    has_commit = "current_commit_vcpu" in df.columns
    has_opt = "purchasing_option" in df.columns

    if has_cost:
        df["current_cost_usd"] = pd.to_numeric(df["current_cost_usd"], errors="coerce")
        if df["current_cost_usd"].isna().any() or (df["current_cost_usd"] < 0).any():
            raise HTTPException(status_code=400, detail="'current_cost_usd' must contain non-negative numbers.")

    if has_commit:
        df["current_commit_vcpu"] = pd.to_numeric(df["current_commit_vcpu"], errors="coerce")
        if df["current_commit_vcpu"].isna().any() or (df["current_commit_vcpu"] < 0).any():
            raise HTTPException(status_code=400, detail="'current_commit_vcpu' must contain non-negative numbers.")

    tail_window = min(168, len(df))
    detected_weekly_cost = (
        round(float(df["current_cost_usd"].iloc[-tail_window:].sum()), 2) if has_cost else None
    )
    detected_commit_mean = (
        round(float(df["current_commit_vcpu"].iloc[-tail_window:].mean()), 2) if has_commit else None
    )

    name = Path(req.filename).stem or "custom_upload"
    points = [
        WorkloadSeriesPoint(
            timestamp=str(r["timestamp"]),
            demand_vcpu=round(float(r["demand_vcpu"]), 2),
            current_cost_usd=round(float(r["current_cost_usd"]), 4) if has_cost else None,
            current_commit_vcpu=round(float(r["current_commit_vcpu"]), 2) if has_commit else None,
            purchasing_option=str(r["purchasing_option"]) if has_opt else None,
        )
        for _, r in df.iterrows()
    ]
    return WorkloadPayloadResponse(
        trace_name=name,
        workload_type="custom",
        hours=len(df),
        min_vcpu=round(float(df["demand_vcpu"].min()), 2),
        mean_vcpu=round(float(df["demand_vcpu"].mean()), 2),
        max_vcpu=round(float(df["demand_vcpu"].max()), 2),
        has_billing_columns=has_cost or has_commit,
        detected_weekly_cost_usd=detected_weekly_cost,
        detected_commit_mean_vcpu=detected_commit_mean,
        points=points,
    )


@router.post("/forecast", response_model=ForecastResponse)
def generate_forecast(req: ForecastRequest) -> ForecastResponse:
    df, name, _ = _resolve_workload_df(req.trace_name, req.demand_series, req.timestamps)
    fc_df, metrics, explanation, _ = _run_forecast_pipeline(df, name, req.model_type, req.test_hours)
    return ForecastResponse(
        trace_name=name,
        model_type=req.model_type,
        points=_to_forecast_points(fc_df),
        metrics=metrics,
        explanation=explanation,
    )


@router.post("/optimize", response_model=OptimizeResponse)
def optimize_workload(req: OptimizeRequest) -> OptimizeResponse:
    """
    End-to-end FinOps optimization pipeline:
    Forecast (+ SHAP) -> Newsvendor C* -> Spot Risk Gate -> Portfolio LP ->
    5-Policy Replay Comparison -> Multi-Cloud Ranking -> Action Cards.
    """
    catalog = PricingCatalog.load_snapshot()
    raw_instance = _get_instance_or_404(catalog, req.provider, req.instance_type)
    instance = _apply_enterprise_discount(raw_instance, req.enterprise_discount_pct)
    df, name, _ = _resolve_workload_df(req.trace_name, req.demand_series, req.timestamps)
    fc_df, fc_metrics, explanation, hist_demand = _run_forecast_pipeline(
        df, name, req.model_type, req.test_hours
    )

    actual = fc_df["actual_demand"].values
    q_fc = {0.10: fc_df["p10"].values, 0.50: fc_df["p50"].values, 0.90: fc_df["p90"].values}
    horizon = len(actual)
    rates = instance.rates_per_vcpu(term=req.term)

    lb30_dec = lookback_policy(
        history_demand=hist_demand,
        horizon_hours=horizon,
        lookback_days=req.lookback_days,
        quantile=0.50,
        cadence=req.cadence,
        actual_test_demand=actual,
    )
    has_csv_billing = bool(
        (req.current_cost_series and len(req.current_cost_series) >= horizon)
        or (req.current_commit_series and len(req.current_commit_series) >= horizon)
    )
    effective_strategy = req.current_strategy
    if effective_strategy == "auto" and has_csv_billing:
        effective_strategy = "csv_billing"

    custom_baseline_commit: Optional[float] = None
    custom_baseline_label = f"Lookback ({req.lookback_days}d)"
    if effective_strategy == "fixed_commit" and req.current_commit_vcpu is not None:
        custom_baseline_commit = float(req.current_commit_vcpu)
        custom_baseline_label = "Your Current Commit"
    elif effective_strategy == "csv_billing" and req.current_commit_series and len(req.current_commit_series) >= horizon:
        custom_baseline_commit = float(np.mean(req.current_commit_series[-horizon:]))
        custom_baseline_label = "Your CSV Commit"

    nv_plan = optimize_commitment(
        quantile_forecasts=q_fc,
        instance=instance,
        term=req.term,
        cadence=req.cadence,
        risk_aversion_shift=req.risk_aversion_shift,
        baseline_commit_vcpu=custom_baseline_commit if custom_baseline_commit is not None else lb30_dec.commitment_mean_vcpu,
        baseline_label=custom_baseline_label,
    )
    spot_plan = assess_spot_allocation(
        forecast_median_vcpu=q_fc[0.50],
        commitment_schedule=nv_plan.commitment_schedule,
        instance=instance,
        workload_tolerance=req.workload_tolerance,
        max_interruption_rate=req.max_interruption_rate,
        catalog=catalog,
    )

    lp_plan = (
        optimize_portfolio_lp(
            quantile_forecasts=q_fc,
            instance=instance,
            allow_spot=req.allow_spot and spot_plan.eligible,
        )
        if req.include_portfolio_lp
        else None
    )

    mc_report = (
        compare_clouds(
            actual_demand=actual,
            quantile_forecasts=q_fc,
            min_vcpu=instance.vcpu,
            min_memory_gb=instance.memory_gb,
            family_category=instance.family_category,
            term=req.term,
            allow_spot=req.allow_spot,
            workload_tolerance=req.workload_tolerance,
            max_interruption_rate=req.max_interruption_rate,
            current_provider=instance.provider,
            catalog=catalog,
        )
        if req.include_multicloud
        else None
    )

    nv_dec = nv_plan.to_policy_decision()
    decisions: List[PolicyDecision] = [
        all_ondemand_policy(horizon, cadence=req.cadence),
        lookback_policy(hist_demand, horizon, lookback_days=7, quantile=0.50, cadence=req.cadence, actual_test_demand=actual),
        lb30_dec,
        point_forecast_policy(q_fc[0.50], cadence=req.cadence),
        nv_dec,
    ]
    if req.allow_spot and spot_plan.eligible:
        nv_spot = nv_plan.to_policy_decision()
        nv_spot.policy_name = f"Newsvendor + Spot ({req.term})"
        nv_spot.spot_schedule = spot_plan.spot_schedule
        decisions.append(nv_spot)

    if effective_strategy == "fixed_commit" and req.current_commit_vcpu is not None:
        decisions.append(
            PolicyDecision(
                policy_name="Your Current Setup",
                cadence=req.cadence,
                commitment_schedule=[float(req.current_commit_vcpu)] * horizon,
                commitment_mean_vcpu=round(float(req.current_commit_vcpu), 2),
                spot_schedule=[0.0] * horizon,
            )
        )
    elif effective_strategy == "csv_billing" and req.current_commit_series and len(req.current_commit_series) >= horizon:
        commit_slice = [float(v) for v in req.current_commit_series[-horizon:]]
        decisions.append(
            PolicyDecision(
                policy_name="Your Current Setup",
                cadence=req.cadence,
                commitment_schedule=commit_slice,
                commitment_mean_vcpu=round(float(np.mean(commit_slice)), 2),
                spot_schedule=[0.0] * horizon,
            )
        )

    decisions.append(
        hindsight_oracle_policy(actual, rates["on_demand"], rates["commit"], cadence=req.cadence)
    )

    sim_results = [
        replay_with_instance(
            demand_vcpu=actual,
            commitment_vcpu=d.commitment_schedule,
            instance=instance,
            term=req.term,
            spot_vcpu=d.spot_schedule or 0.0,
            policy_name=d.policy_name,
        )
        for d in decisions
    ]
    lb_cost = next((r.total_cost for d, r in zip(decisions, sim_results) if d.policy_name == lb30_dec.policy_name), None)
    ora_cost = next((r.total_cost for d, r in zip(decisions, sim_results) if d.policy_name == "Hindsight Oracle"), None)
    nv_sim = next((r for d, r in zip(decisions, sim_results) if d.policy_name == nv_dec.policy_name), sim_results[-1])
    od_sim = next((r for d, r in zip(decisions, sim_results) if d.policy_name == "All On-Demand"), None)

    policy_rows: List[PolicyComparisonItem] = []
    for dec, sim in zip(decisions, sim_results):
        sv_lb = ((lb_cost - sim.total_cost) / lb_cost * 100.0) if lb_cost else 0.0
        regret = ((sim.total_cost - ora_cost) / ora_cost * 100.0) if ora_cost else 0.0
        policy_rows.append(
            PolicyComparisonItem(
                policy=sim.policy_name,
                cadence=dec.cadence,
                commit_mean_vcpu=sim.commitment_mean_vcpu,
                spot_mean_vcpu=sim.spot_mean_vcpu,
                total_cost_usd=sim.total_cost,
                committed_cost_usd=sim.committed_cost,
                ondemand_cost_usd=sim.ondemand_cost,
                spot_cost_usd=sim.spot_cost,
                waste_cost_usd=sim.waste_cost,
                waste_pct=sim.waste_pct,
                utilization_pct=sim.commitment_utilization_pct,
                savings_vs_od_pct=sim.savings_vs_ondemand_pct,
                savings_vs_lookback_pct=round(sv_lb, 2),
                regret_vs_oracle_pct=round(regret, 2),
            )
        )

    current_summary: Optional[CurrentBaselineSummary] = None
    if effective_strategy == "csv_billing" and req.current_cost_series and len(req.current_cost_series) >= horizon:
        actual_csv_cost = round(float(np.sum(req.current_cost_series[-horizon:])), 2)
        commit_mean = (
            round(float(np.mean(req.current_commit_series[-horizon:])), 2)
            if req.current_commit_series and len(req.current_commit_series) >= horizon
            else 0.0
        )
        csv_sim_row = next((r for r in policy_rows if r.policy == "Your Current Setup"), None)
        if csv_sim_row is None and od_sim is not None:
            policy_rows.append(
                PolicyComparisonItem(
                    policy="Your Current Setup",
                    cadence=req.cadence,
                    commit_mean_vcpu=commit_mean,
                    spot_mean_vcpu=0.0,
                    total_cost_usd=actual_csv_cost,
                    committed_cost_usd=0.0,
                    ondemand_cost_usd=actual_csv_cost,
                    spot_cost_usd=0.0,
                    waste_cost_usd=0.0,
                    waste_pct=0.0,
                    utilization_pct=0.0,
                    savings_vs_od_pct=round((od_sim.total_cost - actual_csv_cost) / od_sim.total_cost * 100.0, 2) if od_sim.total_cost else 0.0,
                    savings_vs_lookback_pct=round((lb_cost - actual_csv_cost) / lb_cost * 100.0, 2) if lb_cost else 0.0,
                    regret_vs_oracle_pct=round((actual_csv_cost - ora_cost) / ora_cost * 100.0, 2) if ora_cost else 0.0,
                )
            )
        else:
            csv_sim_row.total_cost_usd = actual_csv_cost
        sav_usd = round(actual_csv_cost - nv_sim.total_cost, 2)
        sav_pct = round((sav_usd / actual_csv_cost * 100.0) if actual_csv_cost > 0 else 0.0, 2)
        current_summary = CurrentBaselineSummary(
            label="Your Uploaded CSV Billing",
            source="csv_billing",
            weekly_cost_usd=actual_csv_cost,
            commit_mean_vcpu=commit_mean,
            waste_pct=csv_sim_row.waste_pct if csv_sim_row else 0.0,
            savings_vs_current_usd=sav_usd,
            savings_vs_current_pct=sav_pct,
            enterprise_discount_pct=req.enterprise_discount_pct,
        )
    elif effective_strategy == "manual_spend" and req.current_weekly_spend_usd is not None:
        manual_cost = round(float(req.current_weekly_spend_usd) * (horizon / 168.0), 2)
        sav_usd = round(manual_cost - nv_sim.total_cost, 2)
        sav_pct = round((sav_usd / manual_cost * 100.0) if manual_cost > 0 else 0.0, 2)
        policy_rows.append(
            PolicyComparisonItem(
                policy="Your Current Setup",
                cadence=req.cadence,
                commit_mean_vcpu=round(float(req.current_commit_vcpu or 0.0), 2),
                spot_mean_vcpu=0.0,
                total_cost_usd=manual_cost,
                committed_cost_usd=0.0,
                ondemand_cost_usd=manual_cost,
                spot_cost_usd=0.0,
                waste_cost_usd=0.0,
                waste_pct=0.0,
                utilization_pct=0.0,
                savings_vs_od_pct=round((od_sim.total_cost - manual_cost) / od_sim.total_cost * 100.0, 2) if od_sim and od_sim.total_cost else 0.0,
                savings_vs_lookback_pct=round((lb_cost - manual_cost) / lb_cost * 100.0, 2) if lb_cost else 0.0,
                regret_vs_oracle_pct=round((manual_cost - ora_cost) / ora_cost * 100.0, 2) if ora_cost else 0.0,
            )
        )
        current_summary = CurrentBaselineSummary(
            label="Your Entered Weekly Spend",
            source="manual_spend",
            weekly_cost_usd=manual_cost,
            commit_mean_vcpu=round(float(req.current_commit_vcpu or 0.0), 2),
            waste_pct=0.0,
            savings_vs_current_usd=sav_usd,
            savings_vs_current_pct=sav_pct,
            enterprise_discount_pct=req.enterprise_discount_pct,
        )
    elif effective_strategy in ("fixed_commit", "csv_billing"):
        cur_row = next((r for r in policy_rows if r.policy == "Your Current Setup"), None)
        if cur_row is not None:
            sav_usd = round(cur_row.total_cost_usd - nv_sim.total_cost, 2)
            sav_pct = round((sav_usd / cur_row.total_cost_usd * 100.0) if cur_row.total_cost_usd > 0 else 0.0, 2)
            current_summary = CurrentBaselineSummary(
                label=f"Your Current Commit ({cur_row.commit_mean_vcpu} vCPUs)",
                source=effective_strategy,
                weekly_cost_usd=cur_row.total_cost_usd,
                commit_mean_vcpu=cur_row.commit_mean_vcpu,
                waste_pct=cur_row.waste_pct,
                savings_vs_current_usd=sav_usd,
                savings_vs_current_pct=sav_pct,
                enterprise_discount_pct=req.enterprise_discount_pct,
            )

    if current_summary is not None:
        nv_plan.recommendation.current_choice = (
            f"{current_summary.label} (${current_summary.weekly_cost_usd:.2f}/wk)"
        )
        nv_plan.recommendation.estimated_savings_usd = round(max(0.0, current_summary.savings_vs_current_usd), 2)

    action_cards: List[OptimizationRecommendation] = [nv_plan.recommendation, spot_plan.recommendation]
    if lp_plan is not None:
        action_cards.append(lp_plan.recommendation)
    if mc_report is not None:
        action_cards.append(mc_report.recommendation)

    return OptimizeResponse(
        trace_name=name,
        model_type=req.model_type,
        instance=instance,
        rates_per_vcpu={k: round(v, 6) for k, v in rates.items()},
        forecast_points=_to_forecast_points(fc_df),
        forecast_metrics=fc_metrics,
        explanation=explanation,
        newsvendor_plan=nv_plan,
        portfolio_lp_plan=lp_plan,
        spot_plan=spot_plan,
        multicloud_report=mc_report,
        current_baseline_summary=current_summary,
        policy_comparison=policy_rows,
        action_cards=action_cards,
    )


@router.post("/replay", response_model=ReplayResponse)
def replay_custom_policy(req: ReplayRequest) -> ReplayResponse:
    """Instant What-If billing replay for interactive dashboard sliders."""
    catalog = PricingCatalog.load_snapshot()
    instance = _get_instance_or_404(catalog, req.provider, req.instance_type)
    sim = replay_with_instance(
        demand_vcpu=req.demand_series,
        commitment_vcpu=req.commitment_vcpu,
        instance=instance,
        term=req.term,
        spot_vcpu=req.spot_vcpu,
        migration_penalty_fraction=req.migration_penalty_fraction,
        policy_name=req.policy_name,
        include_hourly=req.include_hourly,
    )
    return ReplayResponse(instance=instance, result=sim)


@router.post("/multicloud/compare", response_model=MultiCloudReport)
def multicloud_compare(req: MultiCloudRequest) -> MultiCloudReport:
    catalog = PricingCatalog.load_snapshot()
    df, name, _ = _resolve_workload_df(req.trace_name, req.demand_series, req.timestamps)
    fc_df, _, _, _ = _run_forecast_pipeline(df, name, req.model_type, req.test_hours)
    q_fc = {0.10: fc_df["p10"].values, 0.50: fc_df["p50"].values, 0.90: fc_df["p90"].values}
    return compare_clouds(
        actual_demand=fc_df["actual_demand"].values,
        quantile_forecasts=q_fc,
        min_vcpu=req.min_vcpu,
        min_memory_gb=req.min_memory_gb,
        family_category=req.family_category,
        term=req.term,
        allow_spot=req.allow_spot,
        workload_tolerance=req.workload_tolerance,
        max_interruption_rate=req.max_interruption_rate,
        current_provider=req.current_provider,
        catalog=catalog,
    )


@router.post("/rightsizing/analyze", response_model=RightsizingReport)
def rightsizing_analyze(req: RightsizingRequest) -> RightsizingReport:
    catalog = PricingCatalog.load_snapshot()
    instance = _get_instance_or_404(catalog, req.provider, req.instance_type)

    if req.source == "custom":
        if not req.telemetry_rows:
            raise HTTPException(status_code=400, detail="telemetry_rows is required when source='custom'.")
        tel_df = pd.DataFrame(req.telemetry_rows)
    elif req.source == "alibaba":
        path = RAW_DIR / "alibaba_machine_usage.csv"
        if not path.exists():
            raise HTTPException(status_code=404, detail="Alibaba telemetry file not found.")
        tel_df = pd.read_csv(path, nrows=50000)
    else:
        path = RAW_DIR / "azure_vm_cpu_readings.csv"
        if not path.exists():
            raise HTTPException(status_code=404, detail="Azure telemetry file not found.")
        tel_df = pd.read_csv(path, nrows=100000)

    try:
        return analyze_fleet_rightsizing(
            telemetry_df=tel_df,
            current_instance=instance,
            target_headroom_pct=req.target_headroom_pct,
            underutilized_p95_cpu_pct=req.underutilized_p95_cpu_pct,
            catalog=catalog,
            max_resources=req.max_resources,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
