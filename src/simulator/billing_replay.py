"""
Module: billing_replay
Purpose: Simulates deterministic hour-by-hour cloud billing under specified
         purchasing commitments, On-Demand overflow, and Spot interruption risk.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd
from pydantic import BaseModel

from src.pricing.catalog import CommitmentTerm, InstancePricing

NumericSequence = Union[float, Sequence[float], np.ndarray, pd.Series]


class SimulationResult(BaseModel):
    """Aggregated financial and operational metrics from an hourly billing replay."""

    policy_name: str
    hours: int
    commitment_mean_vcpu: float
    spot_mean_vcpu: float
    total_demand_vcpu_hrs: float
    total_cost: float
    committed_cost: float
    ondemand_cost: float
    spot_cost: float
    interruption_penalty_cost: float
    waste_cost: float
    waste_pct: float
    commitment_utilization_pct: float
    ondemand_baseline_cost: float
    savings_vs_ondemand_usd: float
    savings_vs_ondemand_pct: float
    hourly_breakdown: Optional[List[Dict[str, float]]] = None

    def hourly_dataframe(self) -> pd.DataFrame:
        """Convert hourly breakdown records into a DataFrame for analysis or plotting."""
        if not self.hourly_breakdown:
            return pd.DataFrame()
        return pd.DataFrame(self.hourly_breakdown)


def _to_hourly_array(value: NumericSequence, length: int, name: str) -> np.ndarray:
    """Broadcast a scalar or validate a 1-D sequence to an array of exact length."""
    if np.isscalar(value):
        arr = np.full(length, float(value), dtype=np.float64)
    else:
        arr = np.asarray(value, dtype=np.float64).reshape(-1)
        if len(arr) != length:
            raise ValueError(f"{name} length ({len(arr)}) must match demand length ({length}).")
    if np.any(arr < 0.0):
        raise ValueError(f"{name} cannot contain negative values.")
    return arr


def replay_billing(
    demand_vcpu: Sequence[float] | np.ndarray | pd.Series,
    commitment_vcpu: NumericSequence,
    on_demand_rate: float,
    commit_rate: float,
    spot_rate: float = 0.0,
    spot_vcpu: NumericSequence = 0.0,
    spot_interruption_rate: float = 0.0,
    migration_penalty_fraction: float = 0.25,
    policy_name: str = "custom",
    seed: int = 42,
    include_hourly: bool = False,
) -> SimulationResult:
    """
    Replay cloud billing hour by hour over a demand series.

    Accounting per hour t:
    - Committed spend: r * C_t (paid regardless of actual demand)
    - Unutilized waste: r * max(0, C_t - D_t)
    - Overflow demand: U_t = max(0, D_t - C_t)
    - Spot capacity: min(U_t, S_t); if interrupted (prob p_int), fails over to On-Demand
      plus migration_penalty_fraction * o.
    - On-Demand spend: o * (U_t - Spot_delivered_t)
    """
    demand = np.asarray(demand_vcpu, dtype=np.float64).reshape(-1)
    n_hours = len(demand)
    if n_hours == 0:
        raise ValueError("demand_vcpu cannot be empty.")
    if np.any(demand < 0.0):
        raise ValueError("demand_vcpu cannot contain negative values.")
    if on_demand_rate <= 0.0 or commit_rate <= 0.0 or spot_rate < 0.0:
        raise ValueError("Pricing rates must be positive (spot_rate >= 0).")
    if not (0.0 <= spot_interruption_rate <= 1.0):
        raise ValueError("spot_interruption_rate must be within [0, 1].")

    commit = _to_hourly_array(commitment_vcpu, n_hours, "commitment_vcpu")
    spot_target = _to_hourly_array(spot_vcpu, n_hours, "spot_vcpu")

    committed_used = np.minimum(demand, commit)
    committed_unused = np.maximum(0.0, commit - demand)
    overflow = np.maximum(0.0, demand - commit)
    spot_requested = np.minimum(overflow, spot_target)

    if spot_interruption_rate > 0.0 and np.any(spot_requested > 0.0):
        rng = np.random.default_rng(seed)
        interrupted = rng.random(n_hours) < spot_interruption_rate
    else:
        interrupted = np.zeros(n_hours, dtype=bool)

    spot_delivered = np.where(interrupted, 0.0, spot_requested)
    spot_fallback_od = np.where(interrupted, spot_requested, 0.0)
    ondemand_vcpu = (overflow - spot_requested) + spot_fallback_od

    committed_cost_arr = commit * commit_rate
    waste_cost_arr = committed_unused * commit_rate
    ondemand_cost_arr = ondemand_vcpu * on_demand_rate
    spot_cost_arr = spot_delivered * spot_rate
    penalty_cost_arr = spot_fallback_od * on_demand_rate * migration_penalty_fraction
    total_cost_arr = committed_cost_arr + ondemand_cost_arr + spot_cost_arr + penalty_cost_arr

    committed_cost = float(np.sum(committed_cost_arr))
    ondemand_cost = float(np.sum(ondemand_cost_arr))
    spot_cost = float(np.sum(spot_cost_arr))
    penalty_cost = float(np.sum(penalty_cost_arr))
    waste_cost = float(np.sum(waste_cost_arr))
    total_cost = float(np.sum(total_cost_arr))

    total_commit_vcpu_hrs = float(np.sum(commit))
    total_used_commit_hrs = float(np.sum(committed_used))
    waste_pct = (waste_cost / committed_cost * 100.0) if committed_cost > 0.0 else 0.0
    util_pct = (total_used_commit_hrs / total_commit_vcpu_hrs * 100.0) if total_commit_vcpu_hrs > 0.0 else 0.0

    od_baseline = float(np.sum(demand * on_demand_rate))
    savings_usd = od_baseline - total_cost
    savings_pct = (savings_usd / od_baseline * 100.0) if od_baseline > 0.0 else 0.0

    hourly_rows: Optional[List[Dict[str, float]]] = None
    if include_hourly:
        hourly_rows = [
            {
                "hour_idx": float(i),
                "demand_vcpu": round(float(demand[i]), 4),
                "commit_vcpu": round(float(commit[i]), 4),
                "ondemand_vcpu": round(float(ondemand_vcpu[i]), 4),
                "spot_vcpu": round(float(spot_delivered[i]), 4),
                "interrupted": float(interrupted[i]),
                "waste_cost": round(float(waste_cost_arr[i]), 6),
                "total_cost": round(float(total_cost_arr[i]), 6),
            }
            for i in range(n_hours)
        ]

    return SimulationResult(
        policy_name=policy_name,
        hours=n_hours,
        commitment_mean_vcpu=round(float(np.mean(commit)), 4),
        spot_mean_vcpu=round(float(np.mean(spot_delivered)), 4),
        total_demand_vcpu_hrs=round(float(np.sum(demand)), 4),
        total_cost=round(total_cost, 4),
        committed_cost=round(committed_cost, 4),
        ondemand_cost=round(ondemand_cost, 4),
        spot_cost=round(spot_cost, 4),
        interruption_penalty_cost=round(penalty_cost, 4),
        waste_cost=round(waste_cost, 4),
        waste_pct=round(waste_pct, 2),
        commitment_utilization_pct=round(util_pct, 2),
        ondemand_baseline_cost=round(od_baseline, 4),
        savings_vs_ondemand_usd=round(savings_usd, 4),
        savings_vs_ondemand_pct=round(savings_pct, 2),
        hourly_breakdown=hourly_rows,
    )


def replay_with_instance(
    demand_vcpu: Sequence[float] | np.ndarray | pd.Series,
    commitment_vcpu: NumericSequence,
    instance: InstancePricing,
    term: CommitmentTerm = "1yr",
    spot_vcpu: NumericSequence = 0.0,
    migration_penalty_fraction: float = 0.25,
    policy_name: str = "custom",
    seed: int = 42,
    include_hourly: bool = False,
) -> SimulationResult:
    """Convenience wrapper executing replay_billing with normalized rates from an InstancePricing SKU."""
    rates = instance.rates_per_vcpu(term=term)
    return replay_billing(
        demand_vcpu=demand_vcpu,
        commitment_vcpu=commitment_vcpu,
        on_demand_rate=rates["on_demand"],
        commit_rate=rates["commit"],
        spot_rate=rates["spot"],
        spot_vcpu=spot_vcpu,
        spot_interruption_rate=rates["spot_interruption_rate"],
        migration_penalty_fraction=migration_penalty_fraction,
        policy_name=policy_name,
        seed=seed,
        include_hourly=include_hourly,
    )
