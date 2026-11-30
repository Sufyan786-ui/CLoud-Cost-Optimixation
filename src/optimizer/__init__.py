"""Optimizer package for uncertainty-aware commitment sizing, Spot risk, rightsizing, and multi-cloud matching."""

from src.optimizer.commitment_optimizer import (
    CommitmentPlan,
    OptimizationRecommendation,
    calibrate_quantiles,
    optimize_commitment,
    optimize_portfolio_lp,
    solve_newsvendor_commitment,
)
from src.optimizer.multi_cloud import CloudOptionComparison, MultiCloudReport, compare_clouds
from src.optimizer.rightsizing import RightsizingReport, VMRecommendationItem, analyze_fleet_rightsizing
from src.optimizer.spot_risk import SpotAllocationPlan, WorkloadFaultTolerance, assess_spot_allocation

__all__ = [
    "CloudOptionComparison",
    "CommitmentPlan",
    "MultiCloudReport",
    "OptimizationRecommendation",
    "RightsizingReport",
    "SpotAllocationPlan",
    "VMRecommendationItem",
    "WorkloadFaultTolerance",
    "analyze_fleet_rightsizing",
    "assess_spot_allocation",
    "calibrate_quantiles",
    "compare_clouds",
    "optimize_commitment",
    "optimize_portfolio_lp",
    "solve_newsvendor_commitment",
]
