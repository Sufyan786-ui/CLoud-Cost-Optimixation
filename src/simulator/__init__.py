"""Simulator package for deterministic hourly billing replay and policy benchmark evaluation."""

from src.simulator.billing_replay import SimulationResult, replay_billing, replay_with_instance
from src.simulator.policies import (
    Cadence,
    PolicyDecision,
    all_ondemand_policy,
    hindsight_oracle_policy,
    lookback_policy,
    point_forecast_policy,
)

__all__ = [
    "Cadence",
    "PolicyDecision",
    "SimulationResult",
    "all_ondemand_policy",
    "hindsight_oracle_policy",
    "lookback_policy",
    "point_forecast_policy",
    "replay_billing",
    "replay_with_instance",
]
