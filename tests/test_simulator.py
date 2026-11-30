"""
Test suite: test_simulator
Purpose: Unit and integration tests for the deterministic billing-replay simulator.
"""

import numpy as np
import pytest

from src.pricing import PricingCatalog
from src.simulator import (
    all_ondemand_policy,
    hindsight_oracle_policy,
    lookback_policy,
    point_forecast_policy,
    replay_billing,
    replay_with_instance,
)


def test_all_ondemand_and_exact_commit_accounting():
    demand = [10.0, 20.0, 30.0]  # total 60 vCPU-hrs
    od_res = replay_billing(demand, commitment_vcpu=0.0, on_demand_rate=0.05, commit_rate=0.03)
    assert pytest.approx(od_res.total_cost) == 3.00
    assert od_res.waste_cost == 0.0
    assert od_res.savings_vs_ondemand_pct == 0.0

    # Commit 15 vCPUs across 3 hours: hour 0 wastes 5; hours 1 & 2 overflow 5 & 15.
    res = replay_billing(
        demand, commitment_vcpu=15.0, on_demand_rate=0.05, commit_rate=0.03, include_hourly=True
    )
    assert pytest.approx(res.committed_cost) == 45.0 * 0.03
    assert pytest.approx(res.waste_cost) == 5.0 * 0.03
    assert pytest.approx(res.ondemand_cost) == 20.0 * 0.05
    assert pytest.approx(res.total_cost) == res.committed_cost + res.ondemand_cost
    assert len(res.hourly_dataframe()) == 3


def test_spot_interruption_triggers_fallback_and_penalty():
    demand = [100.0] * 10
    no_int = replay_billing(
        demand,
        commitment_vcpu=60.0,
        on_demand_rate=0.05,
        commit_rate=0.03,
        spot_rate=0.02,
        spot_vcpu=40.0,
        spot_interruption_rate=0.0,
    )
    always_int = replay_billing(
        demand,
        commitment_vcpu=60.0,
        on_demand_rate=0.05,
        commit_rate=0.03,
        spot_rate=0.02,
        spot_vcpu=40.0,
        spot_interruption_rate=1.0,
        migration_penalty_fraction=0.25,
    )
    assert pytest.approx(no_int.spot_cost) == 400.0 * 0.02
    assert no_int.ondemand_cost == 0.0
    assert always_int.spot_cost == 0.0
    assert pytest.approx(always_int.ondemand_cost) == 400.0 * 0.05
    assert pytest.approx(always_int.interruption_penalty_cost) == 400.0 * 0.05 * 0.25


def test_policies_and_oracle_dominance_on_growing_demand():
    inst = PricingCatalog.load_snapshot().load_default_instance()
    rates = inst.rates_per_vcpu("1yr")
    history = np.linspace(40.0, 70.0, 240)
    actual_future = np.linspace(80.0, 120.0, 168)
    p50_forecast = actual_future * 0.95

    decisions = [
        all_ondemand_policy(168),
        lookback_policy(history, 168, lookback_days=10, quantile=0.50),
        point_forecast_policy(p50_forecast),
        hindsight_oracle_policy(actual_future, rates["on_demand"], rates["commit"]),
    ]
    costs = {
        d.policy_name: replay_with_instance(actual_future, d.commitment_schedule, inst, "1yr").total_cost
        for d in decisions
    }
    assert costs["Hindsight Oracle"] <= costs["Point Forecast (p50)"]
    assert costs["Hindsight Oracle"] <= costs["Lookback (10d, p50)"]
    assert costs["Hindsight Oracle"] < costs["All On-Demand"]
