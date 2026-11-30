"""
Module: multi_cloud
Purpose: Cross-cloud instance matching (vCPU, RAM, architecture) and optimized
         total-cost comparison ranking across AWS, Azure, and GCP.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
from pydantic import BaseModel, Field

from src.optimizer.commitment_optimizer import (
    OptimizationRecommendation,
    optimize_commitment,
)
from src.optimizer.spot_risk import WorkloadFaultTolerance, assess_spot_allocation
from src.pricing.catalog import CommitmentTerm, FamilyCategory, PricingCatalog, ProviderName
from src.simulator.billing_replay import replay_with_instance


class CloudOptionComparison(BaseModel):
    """Optimized cost breakdown for a single provider equivalent SKU."""

    provider: ProviderName
    region: str
    instance_type: str
    vcpu: int
    memory_gb: float
    ondemand_baseline_usd: float
    optimized_total_usd: float
    committed_vcpu: float
    spot_mean_vcpu: float
    savings_vs_ondemand_pct: float
    waste_pct: float
    spot_interruption_rate: float


class MultiCloudReport(BaseModel):
    """Ranked multi-cloud cost comparison and migration recommendation card."""

    cheapest_provider: ProviderName
    cheapest_instance: str
    baseline_provider: ProviderName
    baseline_instance: str
    rankings: List[CloudOptionComparison] = Field(default_factory=list)
    recommendation: OptimizationRecommendation


def compare_clouds(
    actual_demand: Sequence[float] | np.ndarray,
    quantile_forecasts: Dict[float, Sequence[float] | np.ndarray],
    min_vcpu: int = 2,
    min_memory_gb: float = 8.0,
    family_category: Optional[FamilyCategory] = "general_purpose",
    term: CommitmentTerm = "1yr",
    allow_spot: bool = False,
    workload_tolerance: WorkloadFaultTolerance = "web_scalable",
    max_interruption_rate: float = 0.15,
    current_provider: ProviderName = "aws",
    catalog: Optional[PricingCatalog] = None,
) -> MultiCloudReport:
    """
    Evaluate total optimized cost (Newsvendor Commitment + optional Spot + On-Demand)
    across comparable AWS, Azure, and GCP SKUs and rank cheapest-first.
    """
    cat = catalog if catalog is not None else PricingCatalog.load_snapshot()
    equivalents = cat.find_equivalents(
        min_vcpu=min_vcpu,
        min_memory_gb=min_memory_gb,
        family_category=family_category,
    )
    if not equivalents:
        raise ValueError(
            f"No catalog instances satisfy min_vcpu={min_vcpu}, min_memory_gb={min_memory_gb}."
        )

    qs = sorted(quantile_forecasts.keys())
    mid_q = qs[len(qs) // 2]
    p50_fc = quantile_forecasts[mid_q]

    comparisons: List[CloudOptionComparison] = []
    for provider, skus in equivalents.items():
        # Pick the lowest-cost equivalent SKU in that provider for the target hardware shape.
        sku = skus[0]
        plan = optimize_commitment(
            quantile_forecasts=quantile_forecasts,
            instance=sku,
            term=term,
            cadence="weekly",
        )
        spot_sched: Sequence[float] | float = 0.0
        if allow_spot:
            spot_plan = assess_spot_allocation(
                forecast_median_vcpu=p50_fc,
                commitment_schedule=plan.commitment_schedule,
                instance=sku,
                workload_tolerance=workload_tolerance,
                max_interruption_rate=max_interruption_rate,
                catalog=cat,
            )
            spot_sched = spot_plan.spot_schedule

        sim = replay_with_instance(
            demand_vcpu=actual_demand,
            commitment_vcpu=plan.commitment_schedule,
            instance=sku,
            term=term,
            spot_vcpu=spot_sched,
            policy_name=f"{provider}-{sku.instance_type}",
        )
        comparisons.append(
            CloudOptionComparison(
                provider=sku.provider,
                region=sku.region,
                instance_type=sku.instance_type,
                vcpu=sku.vcpu,
                memory_gb=sku.memory_gb,
                ondemand_baseline_usd=round(sim.ondemand_baseline_cost, 2),
                optimized_total_usd=round(sim.total_cost, 2),
                committed_vcpu=plan.commitment_mean_vcpu,
                spot_mean_vcpu=round(sim.spot_mean_vcpu, 2),
                savings_vs_ondemand_pct=sim.savings_vs_ondemand_pct,
                waste_pct=sim.waste_pct,
                spot_interruption_rate=sku.spot_interruption_rate,
            )
        )

    comparisons.sort(key=lambda c: c.optimized_total_usd)
    winner = comparisons[0]
    baseline = next((c for c in comparisons if c.provider == current_provider), comparisons[-1])
    delta_usd = max(0.0, baseline.optimized_total_usd - winner.optimized_total_usd)
    delta_pct = (
        (delta_usd / baseline.optimized_total_usd * 100.0)
        if baseline.optimized_total_usd > 0.0
        else 0.0
    )

    if winner.provider == baseline.provider:
        headline = f"Stay on {winner.provider.upper()} {winner.instance_type} (lowest total cost)"
        reason = (
            f"After Newsvendor commitment sizing ({term})"
            + (" + Spot overflow" if allow_spot else "")
            + f", {winner.provider.upper()} beats other clouds at ${winner.optimized_total_usd:.2f}."
        )
    else:
        headline = (
            f"Move portable workload from {baseline.provider.upper()} {baseline.instance_type} "
            f"to {winner.provider.upper()} {winner.instance_type} (-{delta_pct:.1f}%)"
        )
        reason = (
            f"Total optimized bill drops from ${baseline.optimized_total_usd:.2f} to "
            f"${winner.optimized_total_usd:.2f} (saves ${delta_usd:.2f}) with equivalent "
            f"{winner.vcpu} vCPU / {winner.memory_gb:.0f} GB specs."
        )

    rec = OptimizationRecommendation(
        category="multi_cloud",
        headline=headline,
        current_choice=f"{baseline.provider.upper()} {baseline.instance_type} (${baseline.optimized_total_usd:.2f})",
        recommended_choice=f"{winner.provider.upper()} {winner.instance_type} (${winner.optimized_total_usd:.2f})",
        reason=reason,
        estimated_savings_usd=round(delta_usd, 2),
        risk_level="low",
        metadata={"cheapest_provider": winner.provider, "delta_pct": round(delta_pct, 2)},
    )

    return MultiCloudReport(
        cheapest_provider=winner.provider,
        cheapest_instance=winner.instance_type,
        baseline_provider=baseline.provider,
        baseline_instance=baseline.instance_type,
        rankings=comparisons,
        recommendation=rec,
    )
