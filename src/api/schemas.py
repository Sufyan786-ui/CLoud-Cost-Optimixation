"""
Module: schemas
Purpose: Pydantic request and response schemas for API endpoints
         (workload, forecast, optimization, replay, rightsizing, and multi-cloud).
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from src.explainability.shap_explainer import ForecastExplanation
from src.optimizer.commitment_optimizer import CommitmentPlan, OptimizationRecommendation
from src.optimizer.multi_cloud import MultiCloudReport
from src.optimizer.rightsizing import RightsizingReport
from src.optimizer.spot_risk import SpotAllocationPlan, WorkloadFaultTolerance
from src.pricing.catalog import CommitmentTerm, FamilyCategory, InstancePricing, ProviderName
from src.simulator.billing_replay import SimulationResult
from src.simulator.policies import Cadence

ForecastModelType = Literal["lgbm", "lstm"]
CurrentStrategyType = Literal["auto", "on_demand", "fixed_commit", "manual_spend", "csv_billing"]


class HealthResponse(BaseModel):
    status: str
    version: str
    pricing_skus: int
    available_presets: List[str]


class PresetTraceInfo(BaseModel):
    trace_name: str
    workload_type: str
    hours: int
    min_vcpu: float
    mean_vcpu: float
    max_vcpu: float
    start_timestamp: str
    end_timestamp: str


class WorkloadSeriesPoint(BaseModel):
    timestamp: str
    demand_vcpu: float
    current_cost_usd: Optional[float] = None
    current_commit_vcpu: Optional[float] = None
    purchasing_option: Optional[str] = None


class WorkloadPayloadResponse(BaseModel):
    trace_name: str
    workload_type: str
    hours: int
    min_vcpu: float
    mean_vcpu: float
    max_vcpu: float
    has_billing_columns: bool = False
    detected_weekly_cost_usd: Optional[float] = None
    detected_commit_mean_vcpu: Optional[float] = None
    points: List[WorkloadSeriesPoint]


class WorkloadUploadRequest(BaseModel):
    filename: str = "custom_workload.csv"
    csv_content: str = Field(..., min_length=10)


class ForecastPoint(BaseModel):
    timestamp: str
    actual_demand: float
    horizon_step: int
    p10: float
    p50: float
    p90: float


class ForecastRequest(BaseModel):
    trace_name: Optional[str] = "azure_seasonal"
    demand_series: Optional[List[float]] = None
    timestamps: Optional[List[str]] = None
    model_type: ForecastModelType = "lgbm"
    test_hours: int = Field(168, ge=24, le=336)


class ForecastResponse(BaseModel):
    trace_name: str
    model_type: ForecastModelType
    points: List[ForecastPoint]
    metrics: Dict[str, float]
    explanation: Optional[ForecastExplanation] = None


class OptimizeRequest(BaseModel):
    trace_name: Optional[str] = "azure_seasonal"
    demand_series: Optional[List[float]] = None
    timestamps: Optional[List[str]] = None
    model_type: ForecastModelType = "lgbm"
    provider: ProviderName = "aws"
    instance_type: str = "m5.large"
    term: CommitmentTerm = "1yr"
    cadence: Cadence = "weekly"
    lookback_days: int = Field(30, ge=1, le=90)
    allow_spot: bool = False
    workload_tolerance: WorkloadFaultTolerance = "web_scalable"
    max_interruption_rate: float = Field(0.15, ge=0.0, le=1.0)
    risk_aversion_shift: float = Field(0.0, ge=-0.25, le=0.25)
    include_portfolio_lp: bool = True
    include_multicloud: bool = True
    test_hours: int = Field(168, ge=24, le=336)
    current_strategy: CurrentStrategyType = "auto"
    current_commit_vcpu: Optional[float] = Field(default=None, ge=0.0)
    current_weekly_spend_usd: Optional[float] = Field(default=None, ge=0.0)
    enterprise_discount_pct: float = Field(default=0.0, ge=0.0, le=60.0)
    current_cost_series: Optional[List[float]] = None
    current_commit_series: Optional[List[float]] = None


class PolicyComparisonItem(BaseModel):
    policy: str
    cadence: str
    commit_mean_vcpu: float
    spot_mean_vcpu: float
    total_cost_usd: float
    committed_cost_usd: float
    ondemand_cost_usd: float
    spot_cost_usd: float
    waste_cost_usd: float
    waste_pct: float
    utilization_pct: float
    savings_vs_od_pct: float
    savings_vs_lookback_pct: float
    regret_vs_oracle_pct: float


class CurrentBaselineSummary(BaseModel):
    label: str
    source: CurrentStrategyType
    weekly_cost_usd: float
    commit_mean_vcpu: float
    waste_pct: float = 0.0
    savings_vs_current_usd: float
    savings_vs_current_pct: float
    enterprise_discount_pct: float = 0.0


class OptimizeResponse(BaseModel):
    trace_name: str
    model_type: ForecastModelType
    instance: InstancePricing
    rates_per_vcpu: Dict[str, float]
    forecast_points: List[ForecastPoint]
    forecast_metrics: Dict[str, float]
    explanation: Optional[ForecastExplanation] = None
    newsvendor_plan: CommitmentPlan
    portfolio_lp_plan: Optional[CommitmentPlan] = None
    spot_plan: SpotAllocationPlan
    multicloud_report: Optional[MultiCloudReport] = None
    current_baseline_summary: Optional[CurrentBaselineSummary] = None
    policy_comparison: List[PolicyComparisonItem]
    action_cards: List[OptimizationRecommendation]


class ReplayRequest(BaseModel):
    demand_series: List[float] = Field(..., min_length=1)
    commitment_vcpu: float = Field(..., ge=0.0)
    spot_vcpu: float = Field(0.0, ge=0.0)
    provider: ProviderName = "aws"
    instance_type: str = "m5.large"
    term: CommitmentTerm = "1yr"
    migration_penalty_fraction: float = Field(0.25, ge=0.0, le=1.0)
    policy_name: str = "What-If Custom"
    include_hourly: bool = True


class ReplayResponse(BaseModel):
    instance: InstancePricing
    result: SimulationResult


class MultiCloudRequest(BaseModel):
    trace_name: Optional[str] = "azure_seasonal"
    demand_series: Optional[List[float]] = None
    timestamps: Optional[List[str]] = None
    model_type: ForecastModelType = "lgbm"
    min_vcpu: int = Field(2, ge=1)
    min_memory_gb: float = Field(8.0, gt=0.0)
    family_category: Optional[FamilyCategory] = "general_purpose"
    term: CommitmentTerm = "1yr"
    allow_spot: bool = True
    workload_tolerance: WorkloadFaultTolerance = "web_scalable"
    max_interruption_rate: float = Field(0.15, ge=0.0, le=1.0)
    current_provider: ProviderName = "aws"
    test_hours: int = Field(168, ge=24, le=336)


class RightsizingRequest(BaseModel):
    source: Literal["alibaba", "azure", "custom"] = "alibaba"
    provider: ProviderName = "aws"
    instance_type: str = "m5.xlarge"
    target_headroom_pct: float = Field(70.0, ge=10.0, le=95.0)
    underutilized_p95_cpu_pct: float = Field(40.0, ge=5.0, le=95.0)
    max_resources: int = Field(30, ge=1, le=200)
    telemetry_rows: Optional[List[Dict[str, Any]]] = None
