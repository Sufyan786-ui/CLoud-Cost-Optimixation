"""
Module: commitment_optimizer
Purpose: Optimal commitment sizing solver using the newsvendor critical fractile
         C* = F^-1(1 - r/o), conformal interval calibration, and PuLP multi-tier
         portfolio optimization across 3-Yr, 1-Yr, Spot, and On-Demand capacity.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Sequence

import numpy as np
from pydantic import BaseModel, Field
from scipy.optimize import linprog
from scipy.sparse import lil_matrix

from src.pricing.catalog import CommitmentTerm, InstancePricing
from src.simulator.policies import Cadence, PolicyDecision

RiskLevel = Literal["low", "medium", "high"]

# Standard normal z-score for 10th / 90th percentile used for tail extrapolation.
Z_10_90 = 1.2815515655446004


class OptimizationRecommendation(BaseModel):
    """Human-readable 'take this instead of that' FinOps action card."""

    category: Literal["commitment", "spot", "rightsizing", "multi_cloud"]
    headline: str
    current_choice: str
    recommended_choice: str
    reason: str
    estimated_savings_usd: float
    risk_level: RiskLevel = "low"
    metadata: Dict[str, Any] = Field(default_factory=dict)


class CommitmentPlan(BaseModel):
    """Complete uncertainty-aware commitment sizing output."""

    policy_name: str
    cadence: Cadence
    critical_fractile: float
    commitment_schedule: List[float]
    commitment_mean_vcpu: float
    tier_3yr_vcpu: float = 0.0
    tier_1yr_vcpu: float = 0.0
    spot_schedule: List[float] = Field(default_factory=list)
    expected_cost_usd: float = 0.0
    recommendation: OptimizationRecommendation

    def to_policy_decision(self) -> PolicyDecision:
        """Convert to PolicyDecision for direct replay in src.simulator."""
        return PolicyDecision(
            policy_name=self.policy_name,
            cadence=self.cadence,
            commitment_schedule=self.commitment_schedule,
            commitment_mean_vcpu=self.commitment_mean_vcpu,
            spot_schedule=self.spot_schedule,
            metadata={
                "critical_fractile": self.critical_fractile,
                "tier_3yr_vcpu": self.tier_3yr_vcpu,
                "tier_1yr_vcpu": self.tier_1yr_vcpu,
                "recommendation": self.recommendation.model_dump(),
            },
        )


def _normalize_quantile_matrix(
    quantile_forecasts: Dict[float, Sequence[float] | np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Validate and sort quantile forecasts into monotonic arrays:
    returns (sorted_quantiles [Q], values [T, Q]) preventing quantile crossing.
    """
    if not quantile_forecasts:
        raise ValueError("quantile_forecasts cannot be empty.")

    qs = np.array(sorted(quantile_forecasts.keys()), dtype=np.float64)
    if np.any((qs <= 0.0) | (qs >= 1.0)):
        raise ValueError("All quantile levels must lie strictly in (0, 1).")

    cols = [np.asarray(quantile_forecasts[q], dtype=np.float64).reshape(-1) for q in qs]
    lengths = {len(c) for c in cols}
    if len(lengths) != 1 or 0 in lengths:
        raise ValueError("All quantile forecast arrays must share the same positive length.")

    mat = np.column_stack(cols)
    # Enforce non-crossing quantiles per hour via row-wise sort.
    mat = np.maximum(np.sort(mat, axis=1), 0.0)
    return qs, mat


def calibrate_quantiles(
    quantile_forecasts: Dict[float, Sequence[float] | np.ndarray],
    val_actual: Sequence[float] | np.ndarray,
    val_quantiles: Dict[float, Sequence[float] | np.ndarray],
) -> Dict[float, np.ndarray]:
    """
    Apply residual shift & conformal interval calibration using held-out validation data.

    Corrects systematic bias (such as neural network trend under-prediction on growing
    workloads) by shifting the median by empirical median residual and adjusting spread.
    """
    y_val = np.asarray(val_actual, dtype=np.float64).reshape(-1)
    qs_val, mat_val = _normalize_quantile_matrix(val_quantiles)
    qs_fc, mat_fc = _normalize_quantile_matrix(quantile_forecasts)

    if len(y_val) != mat_val.shape[0]:
        raise ValueError("val_actual length must match val_quantiles length.")

    # Median bias correction (additive shift on p50 or nearest central quantile).
    mid_idx = int(np.argmin(np.abs(qs_val - 0.50)))
    median_shift = float(np.median(y_val - mat_val[:, mid_idx]))

    # Conformal symmetric scale adjustment for outer quantiles if >= 2 quantiles exist.
    calibrated: Dict[float, np.ndarray] = {}
    if mat_val.shape[1] >= 2:
        low_val = mat_val[:, 0] + median_shift
        high_val = mat_val[:, -1] + median_shift
        target_cov = float(qs_val[-1] - qs_val[0])
        scores = np.maximum(low_val - y_val, y_val - high_val)
        margin = float(np.quantile(scores, min(1.0, max(0.0, target_cov))))
        half_width_val = np.maximum(0.5 * (high_val - low_val), 1e-6)
        width_scale = max(0.5, min(2.5, float(np.median((half_width_val + margin) / half_width_val))))
    else:
        width_scale = 1.0

    mid_fc_idx = int(np.argmin(np.abs(qs_fc - 0.50)))
    fc_center = mat_fc[:, mid_fc_idx]
    for j, q in enumerate(qs_fc):
        adjusted = (fc_center + median_shift) + (mat_fc[:, j] - fc_center) * width_scale
        calibrated[float(q)] = np.maximum(adjusted, 0.0)

    return calibrated


def _sample_hour_cdf(
    qs: np.ndarray,
    vals: np.ndarray,
    grid_probs: np.ndarray,
) -> np.ndarray:
    """
    Interpolate a continuous hourly demand distribution on `grid_probs` in (0, 1)
    from discrete predicted quantiles, using Gaussian-scaled tail extrapolation.
    """
    if len(qs) == 1:
        return np.full(len(grid_probs), vals[0], dtype=np.float64)

    lower_slope = max(0.0, (vals[min(1, len(vals) - 1)] - vals[0]) / max(qs[min(1, len(qs) - 1)] - qs[0], 1e-3))
    upper_slope = max(0.0, (vals[-1] - vals[max(0, len(vals) - 2)]) / max(qs[-1] - qs[max(0, len(qs) - 2)], 1e-3))

    # Build anchor knots at 0.01 and 0.99 for smooth tail coverage.
    q_min = max(0.0, vals[0] - lower_slope * max(0.0, qs[0] - 0.01) * (1.2 / Z_10_90))
    q_max = max(vals[-1], vals[-1] + upper_slope * max(0.0, 0.99 - qs[-1]) * (1.2 / Z_10_90))

    anchor_q = np.concatenate(([0.01], qs, [0.99]))
    anchor_v = np.concatenate(([q_min], vals, [q_max]))
    return np.maximum(np.interp(grid_probs, anchor_q, anchor_v), 0.0)


def solve_newsvendor_commitment(
    quantile_forecasts: Dict[float, Sequence[float] | np.ndarray],
    on_demand_rate: float,
    commit_rate: float,
    cadence: Cadence = "weekly",
    risk_aversion_shift: float = 0.0,
    n_grid: int = 49,
) -> tuple[List[float], float]:
    """
    Compute optimal commitment schedule C* = F^-1(1 - r/o) over pooled hourly distributions.

    Returns (commitment_schedule_per_hour, critical_fractile).
    """
    if on_demand_rate <= 0.0 or commit_rate <= 0.0:
        raise ValueError("Pricing rates must be strictly positive.")

    qs, mat = _normalize_quantile_matrix(quantile_forecasts)
    n_hours = mat.shape[0]
    raw_fractile = 1.0 - (commit_rate / on_demand_rate)
    target_fractile = max(0.01, min(0.99, raw_fractile + risk_aversion_shift))

    grid_probs = np.linspace(0.02, 0.98, n_grid)
    block_size = n_hours if cadence == "weekly" else 24

    schedule: List[float] = []
    start = 0
    while start < n_hours:
        end = min(start + block_size, n_hours)
        # Pool predictive samples across all hours in the lock-in block to form F_block.
        block_samples = np.concatenate(
            [_sample_hour_cdf(qs, mat[t], grid_probs) for t in range(start, end)]
        )
        c_star = max(0.0, float(np.quantile(block_samples, target_fractile)))
        schedule.extend([c_star] * (end - start))
        start = end

    return schedule, round(target_fractile, 4)


def optimize_commitment(
    quantile_forecasts: Dict[float, Sequence[float] | np.ndarray],
    instance: InstancePricing,
    term: CommitmentTerm = "1yr",
    cadence: Cadence = "weekly",
    risk_aversion_shift: float = 0.0,
    baseline_commit_vcpu: Optional[float] = None,
    baseline_label: str = "Lookback / Median",
) -> CommitmentPlan:
    """
    Produce an uncertainty-aware Newsvendor commitment plan plus a human-readable
    action card explaining what to change and expected weekly/horizon savings.
    """
    rates = instance.rates_per_vcpu(term=term)
    o_rate, r_rate = rates["on_demand"], rates["commit"]

    schedule, fractile = solve_newsvendor_commitment(
        quantile_forecasts=quantile_forecasts,
        on_demand_rate=o_rate,
        commit_rate=r_rate,
        cadence=cadence,
        risk_aversion_shift=risk_aversion_shift,
    )
    c_mean = round(float(np.mean(schedule)), 2)

    qs, mat = _normalize_quantile_matrix(quantile_forecasts)
    grid_probs = np.linspace(0.05, 0.95, 19)
    n_hours = mat.shape[0]

    # Expected cost across interpolated forecast scenarios.
    expected_cost = 0.0
    baseline_cost = 0.0
    ref_commit = float(baseline_commit_vcpu) if baseline_commit_vcpu is not None else float(
        np.mean(mat[:, int(np.argmin(np.abs(qs - 0.50)))])
    )

    for t in range(n_hours):
        d_samples = _sample_hour_cdf(qs, mat[t], grid_probs)
        c_t = schedule[t]
        expected_cost += float(np.mean(r_rate * c_t + o_rate * np.maximum(0.0, d_samples - c_t)))
        baseline_cost += float(np.mean(r_rate * ref_commit + o_rate * np.maximum(0.0, d_samples - ref_commit)))

    est_savings = max(0.0, baseline_cost - expected_cost)
    if c_mean < ref_commit - 1.0:
        headline = f"Reduce {term} commitment from {ref_commit:.1f} to {c_mean:.1f} vCPUs"
        reason = (
            f"Because {term} discount ratio r/o={r_rate/o_rate:.2f}, optimal coverage is "
            f"p{fractile*100:.0f} rather than p50; trimming excess lock-in cuts idle waste."
        )
    elif c_mean > ref_commit + 1.0:
        headline = f"Increase {term} commitment from {ref_commit:.1f} to {c_mean:.1f} vCPUs"
        reason = (
            f"Forecasted demand exceeds {baseline_label}; raising commitment to p{fractile*100:.0f} "
            f"captures {rates['discount_pct']:.1f}% savings instead of overpaying On-Demand."
        )
    else:
        headline = f"Hold {term} commitment near {c_mean:.1f} vCPUs"
        reason = f"Current commitment aligns closely with Newsvendor target p{fractile*100:.0f}."

    rec = OptimizationRecommendation(
        category="commitment",
        headline=headline,
        current_choice=f"{ref_commit:.1f} vCPUs ({baseline_label})",
        recommended_choice=f"{c_mean:.1f} vCPUs ({term} commit on {instance.instance_type})",
        reason=reason,
        estimated_savings_usd=round(est_savings, 2),
        risk_level="low",
        metadata={"critical_fractile": fractile, "term": term, "cadence": cadence},
    )

    return CommitmentPlan(
        policy_name=f"Uncertainty-Aware Newsvendor ({term})",
        cadence=cadence,
        critical_fractile=fractile,
        commitment_schedule=[round(v, 4) for v in schedule],
        commitment_mean_vcpu=c_mean,
        tier_1yr_vcpu=c_mean if term == "1yr" else 0.0,
        tier_3yr_vcpu=c_mean if term == "3yr" else 0.0,
        spot_schedule=[0.0] * n_hours,
        expected_cost_usd=round(expected_cost, 2),
        recommendation=rec,
    )


def optimize_portfolio_lp(
    quantile_forecasts: Dict[float, Sequence[float] | np.ndarray],
    instance: InstancePricing,
    allow_spot: bool = False,
    max_spot_fraction_of_overflow: float = 0.5,
    max_3yr_share_of_median: float = 0.70,
    migration_penalty_fraction: float = 0.25,
) -> CommitmentPlan:
    """
    Two-stage stochastic Linear Program (via PuLP) optimizing a blended cloud portfolio:
      - 3-Yr Base Commitment (C3)
      - 1-Yr Flexible Commitment (C1)
      - Optional Spot Overflow Tier (S_t) priced at risk-adjusted effective Spot rate
      - On-Demand Peak Buffer (O_t)
    """
    qs, mat = _normalize_quantile_matrix(quantile_forecasts)
    n_hours = mat.shape[0]
    scen_probs = np.array([0.20, 0.35, 0.30, 0.15])
    # Sample 4 demand scenarios per hour (p10, p35, p50, p85) from the interpolated CDF.
    scen_quantiles = np.array([0.10, 0.35, 0.50, 0.85])
    scenarios = np.zeros((n_hours, len(scen_quantiles)), dtype=np.float64)
    for t in range(n_hours):
        scenarios[t] = _sample_hour_cdf(qs, mat[t], scen_quantiles)

    o_rate = instance.on_demand_per_vcpu
    r1_rate = instance.commit_per_vcpu("1yr")
    r3_rate = instance.commit_per_vcpu("3yr")
    eff_spot = instance.effective_spot_per_vcpu(migration_penalty_fraction=migration_penalty_fraction)
    spot_viable = allow_spot and (eff_spot < o_rate)

    mid_idx = int(np.argmin(np.abs(qs - 0.50)))
    median_mean = float(np.mean(mat[:, mid_idx]))

    n_scen = len(scen_quantiles)
    n_sc = n_hours * n_scen
    n_vars = 2 + 2 * n_sc  # [c3, c1, od_0..od_{M-1}, spot_0..spot_{M-1}]

    c_obj = np.zeros(n_vars, dtype=np.float64)
    c_obj[0] = n_hours * r3_rate
    c_obj[1] = n_hours * r1_rate

    A_ub = lil_matrix((n_sc, n_vars), dtype=np.float64)
    b_ub = np.zeros(n_sc, dtype=np.float64)
    bounds: List[tuple[Optional[float], Optional[float]]] = [
        (0.0, max(0.0, median_mean * max_3yr_share_of_median)),
        (0.0, None),
    ] + [(0.0, None)] * n_sc

    spot_bounds: List[tuple[Optional[float], Optional[float]]] = []
    for t in range(n_hours):
        for s in range(n_scen):
            k = t * n_scen + s
            p_s = float(scen_probs[s])
            demand_ts = float(scenarios[t, s])

            c_obj[2 + k] = p_s * o_rate
            c_obj[2 + n_sc + k] = p_s * eff_spot

            # -c3 - c1 - od_k - spot_k <= -demand_ts
            A_ub[k, 0] = -1.0
            A_ub[k, 1] = -1.0
            A_ub[k, 2 + k] = -1.0
            A_ub[k, 2 + n_sc + k] = -1.0
            b_ub[k] = -demand_ts

            spot_cap = (max_spot_fraction_of_overflow * demand_ts) if spot_viable else 0.0
            spot_bounds.append((0.0, spot_cap))

    bounds.extend(spot_bounds)
    res = linprog(c_obj, A_ub=A_ub.tocsc(), b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"Portfolio LP solver failed: {res.message}")

    c3_val = round(float(res.x[0]), 2)
    c1_val = round(float(res.x[1]), 2)
    total_commit = round(c3_val + c1_val, 2)
    spot_matrix = res.x[2 + n_sc :].reshape(n_hours, n_scen)
    spot_sched = [round(float(np.dot(spot_matrix[t], scen_probs)), 2) for t in range(n_hours)]
    total_exp_cost = round(float(res.fun), 2)
    all_od_cost = float(np.sum(np.dot(scenarios, scen_probs) * o_rate))

    rec = OptimizationRecommendation(
        category="commitment",
        headline=f"Blend {c3_val:.1f} vCPU (3-Yr) + {c1_val:.1f} vCPU (1-Yr)"
        + (f" + {np.mean(spot_sched):.1f} vCPU (Spot)" if spot_viable else ""),
        current_choice=f"All On-Demand (${all_od_cost:.2f})",
        recommended_choice=f"{c3_val:.1f} (3-Yr) + {c1_val:.1f} (1-Yr) + On-Demand buffer",
        reason=(
            "Stochastic HiGHS LP locks steady baseline on 3-Yr discount, layers 1-Yr on medium load, "
            "and leaves volatile spikes on On-Demand/Spot."
        ),
        estimated_savings_usd=round(max(0.0, all_od_cost - total_exp_cost), 2),
        risk_level="medium" if spot_viable else "low",
        metadata={"tier_3yr_vcpu": c3_val, "tier_1yr_vcpu": c1_val, "spot_viable": spot_viable},
    )

    return CommitmentPlan(
        policy_name="Multi-Tier Portfolio LP",
        cadence="weekly",
        critical_fractile=instance.critical_fractile("1yr"),
        commitment_schedule=[total_commit] * n_hours,
        commitment_mean_vcpu=total_commit,
        tier_3yr_vcpu=c3_val,
        tier_1yr_vcpu=c1_val,
        spot_schedule=spot_sched,
        expected_cost_usd=total_exp_cost,
        recommendation=rec,
    )
