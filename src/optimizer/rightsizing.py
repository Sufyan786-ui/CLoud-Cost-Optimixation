"""
Module: rightsizing
Purpose: Identify over-provisioned VM/machine workloads using CPU & memory telemetry
         and recommend optimal smaller or differently shaped instances before committing.
"""

from __future__ import annotations

import math
from typing import List, Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from src.optimizer.commitment_optimizer import OptimizationRecommendation
from src.pricing.catalog import InstancePricing, PricingCatalog, ProviderName

HOURS_PER_WEEK = 168.0


class VMRecommendationItem(BaseModel):
    """Per-machine/VM rightsizing diagnostic and target SKU."""

    resource_id: str
    current_instance: str
    recommended_instance: str
    p95_cpu_pct: float
    p95_mem_pct: Optional[float] = None
    action: str
    weekly_savings_usd: float


class RightsizingReport(BaseModel):
    """Fleet-wide rightsizing summary with prescriptive 'take this instead' cards."""

    provider: ProviderName
    total_resources_analyzed: int
    oversized_count: int
    current_weekly_od_cost_usd: float
    recommended_weekly_od_cost_usd: float
    total_weekly_savings_usd: float
    savings_pct: float
    items: List[VMRecommendationItem] = Field(default_factory=list)
    recommendations: List[OptimizationRecommendation] = Field(default_factory=list)


def _detect_columns(df: pd.DataFrame) -> tuple[str, str, Optional[str]]:
    """Auto-detect resource ID, CPU utilization %, and optional memory utilization % columns."""
    cols = set(df.columns)
    if "machine_id" in cols and "cpu_util_percent" in cols:
        return "machine_id", "cpu_util_percent", "mem_util_percent" if "mem_util_percent" in cols else None
    if "vm_id" in cols and ("max_cpu" in cols or "avg_cpu" in cols):
        cpu_col = "max_cpu" if "max_cpu" in cols else "avg_cpu"
        return "vm_id", cpu_col, "mem_util_percent" if "mem_util_percent" in cols else None
    if "resource_id" in cols and "cpu_util_percent" in cols:
        return "resource_id", "cpu_util_percent", "mem_util_percent" if "mem_util_percent" in cols else None
    raise ValueError(
        f"Could not infer telemetry columns from {list(df.columns)}. "
        "Expected Alibaba (machine_id, cpu_util_percent) or Azure (vm_id, avg_cpu/max_cpu) schema."
    )


def analyze_fleet_rightsizing(
    telemetry_df: pd.DataFrame,
    current_instance: Optional[InstancePricing] = None,
    target_headroom_pct: float = 70.0,
    underutilized_p95_cpu_pct: float = 40.0,
    catalog: Optional[PricingCatalog] = None,
    max_resources: int = 100,
) -> RightsizingReport:
    """
    Analyze per-VM/machine CPU and memory telemetry and recommend downsizing
    oversized instances *before* purchasing long-term Savings Plans or RIs.
    """
    if telemetry_df.empty:
        raise ValueError("telemetry_df cannot be empty.")
    if not (10.0 <= target_headroom_pct <= 95.0):
        raise ValueError("target_headroom_pct must lie in [10, 95].")

    cat = catalog if catalog is not None else PricingCatalog.load_snapshot()
    cur_inst = current_instance or cat.get_instance("aws", "m5.xlarge")
    id_col, cpu_col, mem_col = _detect_columns(telemetry_df)

    provider_skus = cat.list_instances(provider=cur_inst.provider, region=cur_inst.region)
    if not provider_skus:
        provider_skus = cat.list_instances(provider=cur_inst.provider)

    grouped = telemetry_df.groupby(id_col, sort=True)
    items: List[VMRecommendationItem] = []
    recs: List[OptimizationRecommendation] = []
    cur_total_weekly = 0.0
    rec_total_weekly = 0.0
    oversized_count = 0

    for idx, (res_id, grp) in enumerate(grouped):
        if idx >= max_resources:
            break

        p95_cpu = float(np.percentile(grp[cpu_col].dropna().values, 95))
        p95_mem = float(np.percentile(grp[mem_col].dropna().values, 95)) if mem_col else None

        cur_weekly = cur_inst.on_demand_hr * HOURS_PER_WEEK
        cur_total_weekly += cur_weekly

        # Required specs to keep P95 utilization <= target_headroom_pct.
        req_vcpu = max(1, int(math.ceil(cur_inst.vcpu * (p95_cpu / target_headroom_pct))))
        if p95_mem is not None:
            req_mem = cur_inst.memory_gb * (p95_mem / target_headroom_pct)
        else:
            req_mem = cur_inst.memory_gb * (req_vcpu / cur_inst.vcpu)

        candidates = [
            sku for sku in provider_skus
            if sku.vcpu >= req_vcpu and sku.memory_gb >= req_mem and sku.on_demand_hr < cur_inst.on_demand_hr
        ]
        candidates.sort(key=lambda s: (s.on_demand_hr, s.vcpu, s.memory_gb))

        if p95_cpu < underutilized_p95_cpu_pct and candidates:
            best = candidates[0]
            oversized_count += 1
            rec_weekly = best.on_demand_hr * HOURS_PER_WEEK
            savings = cur_weekly - rec_weekly
            if best.family_category != cur_inst.family_category:
                action = f"Switch family ({cur_inst.instance_type} -> {best.instance_type})"
            else:
                action = f"Downsize ({cur_inst.instance_type} -> {best.instance_type})"
            rec_name = best.instance_type
        else:
            rec_weekly = cur_weekly
            savings = 0.0
            action = "Keep current size"
            rec_name = cur_inst.instance_type

        rec_total_weekly += rec_weekly
        items.append(
            VMRecommendationItem(
                resource_id=str(res_id),
                current_instance=cur_inst.instance_type,
                recommended_instance=rec_name,
                p95_cpu_pct=round(p95_cpu, 2),
                p95_mem_pct=round(p95_mem, 2) if p95_mem is not None else None,
                action=action,
                weekly_savings_usd=round(savings, 2),
            )
        )

    total_savings = max(0.0, cur_total_weekly - rec_total_weekly)
    savings_pct = (total_savings / cur_total_weekly * 100.0) if cur_total_weekly > 0.0 else 0.0

    # Aggregate into concise dashboard cards grouped by recommended instance change.
    by_target: dict[str, List[VMRecommendationItem]] = {}
    for item in items:
        if item.weekly_savings_usd > 0.0:
            by_target.setdefault(item.recommended_instance, []).append(item)

    for target_sku, group in sorted(by_target.items(), key=lambda kv: -sum(i.weekly_savings_usd for i in kv[1])):
        grp_savings = sum(i.weekly_savings_usd for i in group)
        avg_p95_cpu = float(np.mean([i.p95_cpu_pct for i in group]))
        mem_vals = [i.p95_mem_pct for i in group if i.p95_mem_pct is not None]
        mem_note = f", P95 RAM {np.mean(mem_vals):.1f}%" if mem_vals else ""
        recs.append(
            OptimizationRecommendation(
                category="rightsizing",
                headline=f"Downsize {len(group)} node(s) from {cur_inst.instance_type} to {target_sku} before committing",
                current_choice=f"{len(group)}x {cur_inst.instance_type} (P95 CPU {avg_p95_cpu:.1f}%{mem_note})",
                recommended_choice=f"{len(group)}x {target_sku}",
                reason=(
                    f"Rightsize first, commit second: peak P95 utilization stays under {target_headroom_pct:.0f}% "
                    f"even on {target_sku}, avoiding locking waste into a 1-Yr/3-Yr contract."
                ),
                estimated_savings_usd=round(grp_savings, 2),
                risk_level="low",
                metadata={"count": len(group), "target_sku": target_sku},
            )
        )

    return RightsizingReport(
        provider=cur_inst.provider,
        total_resources_analyzed=len(items),
        oversized_count=oversized_count,
        current_weekly_od_cost_usd=round(cur_total_weekly, 2),
        recommended_weekly_od_cost_usd=round(rec_total_weekly, 2),
        total_weekly_savings_usd=round(total_savings, 2),
        savings_pct=round(savings_pct, 2),
        items=items,
        recommendations=recs,
    )
