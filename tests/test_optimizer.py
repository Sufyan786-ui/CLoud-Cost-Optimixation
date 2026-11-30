"""
Test suite: test_optimizer
Purpose: Unit and integration tests for Newsvendor commitment sizing, PuLP portfolio LP,
         conformal calibration, Spot risk gating, fleet rightsizing, and multi-cloud ranking.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.optimizer import (
    analyze_fleet_rightsizing,
    assess_spot_allocation,
    calibrate_quantiles,
    compare_clouds,
    optimize_commitment,
    optimize_portfolio_lp,
    solve_newsvendor_commitment,
)
from src.pricing import PricingCatalog
from src.simulator import point_forecast_policy, replay_with_instance

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_newsvendor_commitment_respects_critical_fractile():
    # Symmetric distribution centered at 100, spread +/- 20.
    n = 168
    q_forecasts = {
        0.10: np.full(n, 80.0),
        0.50: np.full(n, 100.0),
        0.90: np.full(n, 120.0),
    }
    # r/o = 0.625 => critical fractile = 0.375 (< 0.50), so C* must be strictly below median 100.
    sched_1yr, fractile_1yr = solve_newsvendor_commitment(q_forecasts, on_demand_rate=0.048, commit_rate=0.030)
    assert pytest.approx(fractile_1yr, abs=1e-4) == 0.375
    assert 80.0 < sched_1yr[0] < 100.0

    # Deeper discount r/o = 0.25 => fractile = 0.75 (> 0.50), so C* must be strictly above median 100.
    sched_deep, fractile_deep = solve_newsvendor_commitment(q_forecasts, on_demand_rate=0.048, commit_rate=0.012)
    assert pytest.approx(fractile_deep, abs=1e-4) == 0.75
    assert sched_deep[0] > 100.0


def test_conformal_calibration_fixes_underprediction_bias():
    val_actual = np.full(48, 120.0)
    val_q = {0.10: np.full(48, 90.0), 0.50: np.full(48, 100.0), 0.90: np.full(48, 110.0)}
    test_q = {0.10: np.full(24, 95.0), 0.50: np.full(24, 105.0), 0.90: np.full(24, 115.0)}

    calibrated = calibrate_quantiles(test_q, val_actual=val_actual, val_quantiles=val_q)
    # Median bias was +20, so calibrated p50 should shift up to ~125.
    assert pytest.approx(np.mean(calibrated[0.50]), abs=1.0) == 125.0
    assert np.all(calibrated[0.90] > calibrated[0.50])


def test_newsvendor_beats_p50_on_seasonal_trace():
    inst = PricingCatalog.load_snapshot().load_default_instance()
    fc_df = pd.read_csv(PROJECT_ROOT / "models" / "forecasting" / "preds_lstm_azure_seasonal.csv")
    q_fc = {0.10: fc_df["p10"].values, 0.50: fc_df["p50"].values, 0.90: fc_df["p90"].values}
    actual = fc_df["actual_demand"].values

    nv_plan = optimize_commitment(q_fc, instance=inst, term="1yr", cadence="weekly")
    p50_dec = point_forecast_policy(fc_df["p50"].values, cadence="weekly")

    nv_sim = replay_with_instance(actual, nv_plan.commitment_schedule, inst, term="1yr")
    p50_sim = replay_with_instance(actual, p50_dec.commitment_schedule, inst, term="1yr")

    assert nv_sim.total_cost < p50_sim.total_cost
    assert nv_sim.waste_pct < p50_sim.waste_pct
    assert "Reduce 1yr commitment" in nv_plan.recommendation.headline


def test_portfolio_lp_produces_valid_multi_tier_blend():
    inst = PricingCatalog.load_snapshot().load_default_instance()
    q_fc = {
        0.10: np.full(24, 60.0),
        0.50: np.full(24, 90.0),
        0.90: np.full(24, 130.0),
    }
    plan = optimize_portfolio_lp(q_fc, instance=inst, allow_spot=False)
    assert plan.tier_3yr_vcpu > 0.0
    assert plan.tier_3yr_vcpu <= 90.0 * 0.70 + 1e-2
    assert plan.commitment_mean_vcpu == pytest.approx(plan.tier_3yr_vcpu + plan.tier_1yr_vcpu, abs=0.05)
    assert plan.recommendation.estimated_savings_usd > 0.0


def test_spot_risk_gate_skips_high_risk_and_suggests_alternative():
    catalog = PricingCatalog.load_snapshot()
    m5 = catalog.get_instance("aws", "m5.large")  # live interruption rate 0.25 > 0.15
    d2 = catalog.get_instance("azure", "Standard_D2s_v5")  # interruption rate 0.05 <= 0.15

    p50 = np.full(24, 100.0)
    commit = np.full(24, 70.0)

    aws_spot = assess_spot_allocation(p50, commit, m5, workload_tolerance="web_scalable", max_interruption_rate=0.15, catalog=catalog)
    assert aws_spot.eligible is False
    assert aws_spot.spot_mean_vcpu == 0.0
    assert aws_spot.safer_alternative_instance is not None
    assert "Skip Spot on m5.large" in aws_spot.recommendation.headline

    azure_spot = assess_spot_allocation(p50, commit, d2, workload_tolerance="web_scalable", max_interruption_rate=0.15, catalog=catalog)
    assert azure_spot.eligible is True
    assert azure_spot.spot_mean_vcpu == pytest.approx(15.0, abs=0.1)
    assert azure_spot.expected_savings_usd > 0.0


def test_rightsizing_respects_memory_constraint_and_flags_idle_nodes():
    catalog = PricingCatalog.load_snapshot()
    m5_xl = catalog.get_instance("aws", "m5.xlarge")  # 4 vCPU, 16 GB RAM

    df = pd.DataFrame({
        "machine_id": ["idle_node"] * 20 + ["ram_heavy_node"] * 20 + ["busy_node"] * 20,
        "cpu_util_percent": [15.0] * 20 + [18.0] * 20 + [85.0] * 20,
        "mem_util_percent": [20.0] * 20 + [80.0] * 20 + [75.0] * 20,
    })
    report = analyze_fleet_rightsizing(df, current_instance=m5_xl, catalog=catalog)
    by_id = {item.resource_id: item for item in report.items}

    assert by_id["idle_node"].recommended_instance in ("c5.large", "m5.large")
    # ram_heavy_node needs ~18.3 GB (> 16 GB * 80% / 70%) or >= 16 GB; must NOT drop to 4 GB c5.large!
    assert catalog.get_instance("aws", by_id["ram_heavy_node"].recommended_instance).memory_gb >= 16.0
    assert by_id["busy_node"].recommended_instance == "m5.xlarge"
    assert report.total_weekly_savings_usd > 0.0


def test_multi_cloud_comparator_ranks_all_three_providers():
    fc_df = pd.read_csv(PROJECT_ROOT / "models" / "forecasting" / "preds_lstm_azure_seasonal.csv")
    q_fc = {0.10: fc_df["p10"].values, 0.50: fc_df["p50"].values, 0.90: fc_df["p90"].values}
    actual = fc_df["actual_demand"].values

    report = compare_clouds(
        actual_demand=actual,
        quantile_forecasts=q_fc,
        min_vcpu=2,
        min_memory_gb=8.0,
        family_category="general_purpose",
        allow_spot=True,
    )
    providers = [r.provider for r in report.rankings]
    assert set(providers) == {"aws", "azure", "gcp"}
    assert report.rankings[0].optimized_total_usd <= report.rankings[1].optimized_total_usd
    assert report.cheapest_provider == report.rankings[0].provider
