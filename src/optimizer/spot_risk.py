"""
Module: spot_risk
Purpose: Spot interruption risk calculation, effective Spot buffer pricing,
         workload safety eligibility, and safer Spot alternative recommendation.
"""

from __future__ import annotations

from typing import List, Literal, Optional, Sequence

import numpy as np
from pydantic import BaseModel

from src.optimizer.commitment_optimizer import OptimizationRecommendation
from src.pricing.catalog import InstancePricing, PricingCatalog

WorkloadFaultTolerance = Literal["stateless_batch", "web_scalable", "stateful_critical"]


class SpotAllocationPlan(BaseModel):
    """Spot overflow eligibility analysis and prescriptive recommendation."""

    eligible: bool
    workload_tolerance: WorkloadFaultTolerance
    spot_fraction_of_overflow: float
    spot_schedule: List[float]
    spot_mean_vcpu: float
    nominal_spot_per_vcpu: float
    effective_spot_per_vcpu: float
    ondemand_per_vcpu: float
    expected_savings_usd: float
    safer_alternative_instance: Optional[str] = None
    recommendation: OptimizationRecommendation


def _find_safer_spot_alternative(
    current: InstancePricing,
    max_interruption_rate: float,
    migration_penalty_fraction: float,
    catalog: Optional[PricingCatalog] = None,
) -> Optional[InstancePricing]:
    """Find a comparable SKU across clouds with lower Spot interruption risk and positive savings."""
    cat = catalog if catalog is not None else PricingCatalog.load_snapshot()
    candidates = cat.list_instances(
        family_category=current.family_category,
        min_vcpu=current.vcpu,
        min_memory_gb=current.memory_gb,
        arch=current.arch,
    )
    safer = [
        inst for inst in candidates
        if inst.spot_interruption_rate <= max_interruption_rate
        and inst.effective_spot_per_vcpu(migration_penalty_fraction) < current.on_demand_per_vcpu
        and (inst.provider != current.provider or inst.instance_type != current.instance_type)
    ]
    if not safer:
        return None
    safer.sort(key=lambda x: (x.effective_spot_per_vcpu(migration_penalty_fraction), x.spot_interruption_rate))
    return safer[0]


def assess_spot_allocation(
    forecast_median_vcpu: Sequence[float] | np.ndarray,
    commitment_schedule: Sequence[float] | np.ndarray,
    instance: InstancePricing,
    workload_tolerance: WorkloadFaultTolerance = "web_scalable",
    max_interruption_rate: float = 0.15,
    migration_penalty_fraction: float = 0.25,
    catalog: Optional[PricingCatalog] = None,
) -> SpotAllocationPlan:
    """
    Evaluate whether overflow demand above `commitment_schedule` should run on Spot.

    Emits a clear 'skip Spot on X — use Y instead' or 'move overflow to Spot' card.
    """
    p50 = np.asarray(forecast_median_vcpu, dtype=np.float64).reshape(-1)
    commit = np.asarray(commitment_schedule, dtype=np.float64).reshape(-1)
    if len(p50) != len(commit) or len(p50) == 0:
        raise ValueError("forecast_median_vcpu and commitment_schedule must share a non-zero length.")

    overflow = np.maximum(0.0, p50 - commit)
    o_rate = instance.on_demand_per_vcpu
    s_nom = instance.spot_per_vcpu
    s_eff = instance.effective_spot_per_vcpu(migration_penalty_fraction=migration_penalty_fraction)
    p_int = instance.spot_interruption_rate

    if workload_tolerance == "stateful_critical":
        rec = OptimizationRecommendation(
            category="spot",
            headline="Avoid Spot on stateful/critical workload — keep overflow On-Demand",
            current_choice=f"Spot candidate ({instance.instance_type})",
            recommended_choice="On-Demand overflow buffer (0% Spot)",
            reason=(
                "Stateful/latency-critical services cannot safely tolerate sudden 2-minute "
                "Spot reclamation notices; keep overflow on On-Demand."
            ),
            estimated_savings_usd=0.0,
            risk_level="high",
            metadata={"interruption_rate": p_int},
        )
        return SpotAllocationPlan(
            eligible=False,
            workload_tolerance=workload_tolerance,
            spot_fraction_of_overflow=0.0,
            spot_schedule=[0.0] * len(p50),
            spot_mean_vcpu=0.0,
            nominal_spot_per_vcpu=round(s_nom, 6),
            effective_spot_per_vcpu=round(s_eff, 6),
            ondemand_per_vcpu=round(o_rate, 6),
            expected_savings_usd=0.0,
            recommendation=rec,
        )

    safer_alt = _find_safer_spot_alternative(
        instance,
        max_interruption_rate=max_interruption_rate,
        migration_penalty_fraction=migration_penalty_fraction,
        catalog=catalog,
    )

    # Check interruption risk threshold and economic break-even.
    if p_int > max_interruption_rate or s_eff >= o_rate:
        alt_label = (
            f"{safer_alt.provider.upper()} {safer_alt.instance_type} "
            f"(Spot ${safer_alt.spot_per_vcpu:.4f}/vCPU-hr, {safer_alt.spot_interruption_rate*100:.0f}% risk)"
            if safer_alt
            else "On-Demand overflow (0% Spot)"
        )
        alt_savings = (
            float(np.sum(overflow) * 0.5 * (o_rate - safer_alt.effective_spot_per_vcpu(migration_penalty_fraction)))
            if safer_alt
            else 0.0
        )
        rec = OptimizationRecommendation(
            category="spot",
            headline=f"Skip Spot on {instance.instance_type} ({p_int*100:.0f}% risk) — use {alt_label}",
            current_choice=f"{instance.provider.upper()} {instance.instance_type} Spot ({p_int*100:.0f}% risk)",
            recommended_choice=alt_label,
            reason=(
                f"Live interruption rate ({p_int*100:.1f}%) exceeds your {max_interruption_rate*100:.0f}% "
                f"SLA threshold (or fallback overhead erases savings); switch overflow target."
            ),
            estimated_savings_usd=round(max(0.0, alt_savings), 2),
            risk_level="medium" if safer_alt else "high",
            metadata={"interruption_rate": p_int, "safer_alternative": safer_alt.instance_type if safer_alt else None},
        )
        return SpotAllocationPlan(
            eligible=False,
            workload_tolerance=workload_tolerance,
            spot_fraction_of_overflow=0.0,
            spot_schedule=[0.0] * len(p50),
            spot_mean_vcpu=0.0,
            nominal_spot_per_vcpu=round(s_nom, 6),
            effective_spot_per_vcpu=round(s_eff, 6),
            ondemand_per_vcpu=round(o_rate, 6),
            expected_savings_usd=0.0,
            safer_alternative_instance=safer_alt.instance_type if safer_alt else None,
            recommendation=rec,
        )

    # Eligible: stateless batch routes up to 85% of overflow to Spot; web scalable caps at 50%.
    spot_fraction = 0.85 if workload_tolerance == "stateless_batch" else 0.50
    spot_sched = [round(float(val * spot_fraction), 4) for val in overflow]
    est_savings = float(np.sum(spot_sched) * (o_rate - s_eff))

    rec = OptimizationRecommendation(
        category="spot",
        headline=f"Route {spot_fraction*100:.0f}% of overflow spikes to {instance.instance_type} Spot",
        current_choice=f"All overflow on On-Demand (${o_rate:.4f}/vCPU-hr)",
        recommended_choice=(
            f"{np.mean(spot_sched):.1f} avg vCPUs on Spot (${s_nom:.4f}/vCPU-hr, {p_int*100:.1f}% risk)"
        ),
        reason=(
            f"Even after pricing in {p_int*100:.1f}% interruption fallback + migration overhead, "
            f"effective Spot (${s_eff:.4f}) beats On-Demand (${o_rate:.4f}) for {workload_tolerance} overflow."
        ),
        estimated_savings_usd=round(max(0.0, est_savings), 2),
        risk_level="low" if p_int <= 0.08 else "medium",
        metadata={"spot_fraction": spot_fraction, "interruption_rate": p_int},
    )

    return SpotAllocationPlan(
        eligible=True,
        workload_tolerance=workload_tolerance,
        spot_fraction_of_overflow=spot_fraction,
        spot_schedule=spot_sched,
        spot_mean_vcpu=round(float(np.mean(spot_sched)), 2),
        nominal_spot_per_vcpu=round(s_nom, 6),
        effective_spot_per_vcpu=round(s_eff, 6),
        ondemand_per_vcpu=round(o_rate, 6),
        expected_savings_usd=round(max(0.0, est_savings), 2),
        safer_alternative_instance=safer_alt.instance_type if safer_alt else None,
        recommendation=rec,
    )
