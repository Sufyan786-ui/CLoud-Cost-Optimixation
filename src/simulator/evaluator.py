"""
Module: evaluator
Purpose: Comparative analysis runner: computes total cost, savings %, regret vs oracle, and waste metrics.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Dict, List, Optional

import pandas as pd

_PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.pricing.catalog import CommitmentTerm, InstancePricing, PricingCatalog
from src.simulator.billing_replay import replay_with_instance
from src.simulator.policies import (
    Cadence, PolicyDecision, all_ondemand_policy,
    hindsight_oracle_policy, lookback_policy, point_forecast_policy,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRACES_DIR = PROJECT_ROOT / "data" / "processed" / "workload_traces"
FORECASTS_DIR = PROJECT_ROOT / "models" / "forecasting"


def compare_policy_decisions(
    trace_name: str,
    actual_test_demand: pd.Series | List[float],
    decisions: List[PolicyDecision],
    instance: InstancePricing,
    term: CommitmentTerm = "1yr",
    lookback_ref: str = "Lookback (30d, p50)",
    oracle_ref: str = "Hindsight Oracle",
    seed: int = 42,
) -> pd.DataFrame:
    """Replay decisions and compute savings vs On-Demand, vs Lookback, and Oracle regret."""
    results = [
        replay_with_instance(
            actual_test_demand, d.commitment_schedule, instance, term=term,
            spot_vcpu=d.spot_schedule or 0.0, policy_name=d.policy_name, seed=seed,
        )
        for d in decisions
    ]
    costs: Dict[str, float] = {r.policy_name: r.total_cost for r in results}
    lb_cost, ora_cost = costs.get(lookback_ref), costs.get(oracle_ref)

    rows = []
    for d, r in zip(decisions, results):
        sv_lb = ((lb_cost - r.total_cost) / lb_cost * 100.0) if lb_cost else 0.0
        regret = ((r.total_cost - ora_cost) / ora_cost * 100.0) if ora_cost else 0.0
        rows.append({
            "trace": trace_name, "policy": r.policy_name, "cadence": d.cadence,
            "commit_mean_vcpu": r.commitment_mean_vcpu, "total_cost_usd": r.total_cost,
            "waste_pct": r.waste_pct, "utilization_pct": r.commitment_utilization_pct,
            "savings_vs_od_pct": r.savings_vs_ondemand_pct,
            "savings_vs_lookback_pct": round(sv_lb, 2),
            "regret_vs_oracle_pct": round(regret, 2),
        })
    return pd.DataFrame(rows)


def evaluate_trace_baselines(
    trace_path: Path, forecast_path: Path, instance: Optional[InstancePricing] = None,
    term: CommitmentTerm = "1yr", cadence: Cadence = "weekly", test_hours: int = 168,
) -> pd.DataFrame:
    """Evaluate all baseline policies on one workload trace + forecast CSV."""
    inst = instance or PricingCatalog.load_snapshot().load_default_instance()
    trace_df, fc_df = pd.read_csv(trace_path), pd.read_csv(forecast_path)
    hist = trace_df.iloc[:-test_hours]["demand_vcpu"].values
    actual, p50 = fc_df["actual_demand"].values, fc_df["p50"].values
    rates = inst.rates_per_vcpu(term=term)

    decisions = [
        all_ondemand_policy(len(actual), cadence=cadence),
        lookback_policy(hist, len(actual), lookback_days=7, quantile=0.50, cadence=cadence),
        lookback_policy(hist, len(actual), lookback_days=30, quantile=0.50, cadence=cadence),
        point_forecast_policy(p50, cadence=cadence),
        hindsight_oracle_policy(actual, rates["on_demand"], rates["commit"], cadence=cadence),
    ]
    return compare_policy_decisions(trace_path.stem, actual, decisions, inst, term=term)


def evaluate_all_traces(cadence: Cadence = "weekly", term: CommitmentTerm = "1yr") -> pd.DataFrame:
    """Run baseline policy evaluation across all 5 benchmark traces."""
    inst = PricingCatalog.load_snapshot().load_default_instance()
    frames = [
        evaluate_trace_baselines(tp, FORECASTS_DIR / f"preds_lstm_{tp.stem}.csv", inst, term, cadence)
        for tp in sorted(TRACES_DIR.glob("*.csv"))
        if (FORECASTS_DIR / f"preds_lstm_{tp.stem}.csv").exists()
    ]
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    df = evaluate_all_traces()
    cols = ["trace", "policy", "commit_mean_vcpu", "total_cost_usd", "waste_pct", "savings_vs_od_pct", "regret_vs_oracle_pct"]
    print(df[cols].to_string(index=False))