"""
Module: policies
Purpose: Standard benchmark purchasing policies for commitment sizing:
         All-On-Demand, AWS-style Lookback (7/30/60-day), Point Forecast (p50),
         and Hindsight Oracle.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Literal, Optional, Sequence

import numpy as np
from pydantic import BaseModel, Field

Cadence = Literal["weekly", "daily"]


class PolicyDecision(BaseModel):
    """Structured purchasing schedule produced by a sizing policy."""

    policy_name: str
    cadence: Cadence
    commitment_schedule: List[float]
    commitment_mean_vcpu: float
    spot_schedule: List[float] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)


def _block_size_for_cadence(cadence: Cadence, total_hours: int) -> int:
    if cadence == "weekly":
        return total_hours
    if cadence == "daily":
        return 24
    raise ValueError(f"Unsupported cadence '{cadence}'. Expected 'weekly' or 'daily'.")


def _expand_block_commitments(
    total_hours: int,
    cadence: Cadence,
    block_resolver: Callable[[int, int], float],
) -> List[float]:
    """
    Build an hourly commitment schedule by resolving one commitment level per block
    (either the full horizon for 'weekly' or each 24-hour slice for 'daily').
    """
    if total_hours <= 0:
        raise ValueError("total_hours must be positive.")

    block_size = _block_size_for_cadence(cadence, total_hours)
    schedule: List[float] = []
    start = 0
    while start < total_hours:
        end = min(start + block_size, total_hours)
        commit_val = max(0.0, float(block_resolver(start, end)))
        schedule.extend([commit_val] * (end - start))
        start = end
    return schedule


def _build_decision(
    policy_name: str,
    cadence: Cadence,
    commitment_schedule: List[float],
    spot_schedule: Optional[List[float]] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> PolicyDecision:
    n_hours = len(commitment_schedule)
    spots = spot_schedule if spot_schedule is not None else [0.0] * n_hours
    return PolicyDecision(
        policy_name=policy_name,
        cadence=cadence,
        commitment_schedule=[round(v, 4) for v in commitment_schedule],
        commitment_mean_vcpu=round(float(np.mean(commitment_schedule)), 4),
        spot_schedule=[round(v, 4) for v in spots],
        metadata=metadata or {},
    )


def all_ondemand_policy(
    horizon_hours: int,
    cadence: Cadence = "weekly",
) -> PolicyDecision:
    """Policy 1 (Reference): Zero commitment; 100% pay-as-you-go On-Demand."""
    schedule = [0.0] * horizon_hours
    return _build_decision(
        policy_name="All On-Demand",
        cadence=cadence,
        commitment_schedule=schedule,
    )


def lookback_policy(
    history_demand: Sequence[float] | np.ndarray,
    horizon_hours: int,
    lookback_days: int = 30,
    quantile: float = 0.50,
    cadence: Cadence = "weekly",
    actual_test_demand: Optional[Sequence[float] | np.ndarray] = None,
) -> PolicyDecision:
    """
    Policy 2 (Industry Baseline): AWS Cost Explorer / Azure Advisor-style lookback rule.

    Sizes commitment at a chosen empirical quantile of the trailing `lookback_days * 24`
    historical hours. In 'daily' mode, if `actual_test_demand` is supplied, previously
    observed test days roll causally into the lookback window for subsequent days.
    """
    hist = np.asarray(history_demand, dtype=np.float64).reshape(-1)
    if len(hist) == 0:
        raise ValueError("history_demand cannot be empty for lookback_policy.")
    if not (0.0 <= quantile <= 1.0):
        raise ValueError(f"quantile must be in [0, 1], got {quantile}")

    window_hours = max(1, lookback_days * 24)
    test_arr = (
        np.asarray(actual_test_demand, dtype=np.float64).reshape(-1)
        if actual_test_demand is not None
        else None
    )

    def _resolve(start: int, end: int) -> float:
        if start > 0 and test_arr is not None:
            observed = np.concatenate([hist, test_arr[:start]])
        else:
            observed = hist
        window = observed[-window_hours:]
        return float(np.quantile(window, quantile))

    schedule = _expand_block_commitments(horizon_hours, cadence, _resolve)
    return _build_decision(
        policy_name=f"Lookback ({lookback_days}d, p{int(round(quantile * 100))})",
        cadence=cadence,
        commitment_schedule=schedule,
        metadata={"lookback_days": lookback_days, "quantile": quantile},
    )


def point_forecast_policy(
    p50_forecast: Sequence[float] | np.ndarray,
    cadence: Cadence = "weekly",
    aggregation: Literal["mean", "median"] = "mean",
) -> PolicyDecision:
    """
    Policy 3 (Ablation): Sizes commitment directly from the point (median) forecast,
    ignoring demand uncertainty and cost asymmetry between waste and overflow.
    """
    p50 = np.asarray(p50_forecast, dtype=np.float64).reshape(-1)
    if len(p50) == 0:
        raise ValueError("p50_forecast cannot be empty.")

    agg_fn = np.mean if aggregation == "mean" else np.median
    schedule = _expand_block_commitments(
        len(p50),
        cadence,
        lambda start, end: float(agg_fn(p50[start:end])),
    )
    return _build_decision(
        policy_name="Point Forecast (p50)",
        cadence=cadence,
        commitment_schedule=schedule,
        metadata={"aggregation": aggregation},
    )


def hindsight_oracle_policy(
    actual_test_demand: Sequence[float] | np.ndarray,
    on_demand_rate: float,
    commit_rate: float,
    cadence: Cadence = "weekly",
) -> PolicyDecision:
    """
    Policy 5 (Theoretical Upper Bound): Perfect-foresight Newsvendor commitment.

    Computes the exact cost-minimizing fixed (weekly) or daily commitment given full
    knowledge of future realized demand: C* = Q_{1 - r/o}(D_actual).
    """
    actual = np.asarray(actual_test_demand, dtype=np.float64).reshape(-1)
    if len(actual) == 0:
        raise ValueError("actual_test_demand cannot be empty.")
    if on_demand_rate <= 0.0 or commit_rate <= 0.0:
        raise ValueError("Rates must be positive.")

    critical_fractile = max(0.0, min(1.0, 1.0 - (commit_rate / on_demand_rate)))
    schedule = _expand_block_commitments(
        len(actual),
        cadence,
        lambda start, end: float(np.quantile(actual[start:end], critical_fractile)),
    )
    return _build_decision(
        policy_name="Hindsight Oracle",
        cadence=cadence,
        commitment_schedule=schedule,
        metadata={"critical_fractile": round(critical_fractile, 4)},
    )
