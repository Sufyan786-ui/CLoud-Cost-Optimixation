"""
Unit and ASGI integration tests for the FastAPI REST service (src/api/).
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, Optional

import numpy as np

from src.api.app import app


def _asgi_request(
    method: str,
    path: str,
    json_body: Optional[Dict[str, Any]] = None,
    query_string: str = "",
) -> tuple[int, Any]:
    """Execute a real ASGI HTTP request against FastAPI without requiring httpx."""
    raw_body = json.dumps(json_body).encode("utf-8") if json_body is not None else b""
    headers = [(b"content-type", b"application/json")] if json_body is not None else []
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method.upper(),
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("utf-8"),
        "query_string": query_string.encode("utf-8"),
        "headers": headers,
        "client": ("127.0.0.1", 12345),
        "server": ("testserver", 80),
    }

    sent_once = False
    response_status = 500
    response_chunks: list[bytes] = []

    async def receive():
        nonlocal sent_once
        if not sent_once:
            sent_once = True
            return {"type": "http.request", "body": raw_body, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message):
        nonlocal response_status
        if message["type"] == "http.response.start":
            response_status = message["status"]
        elif message["type"] == "http.response.body":
            response_chunks.append(message.get("body", b""))

    asyncio.run(app(scope, receive, send))
    payload = b"".join(response_chunks).decode("utf-8")
    return response_status, (json.loads(payload) if payload else None)


def test_health_and_catalog_and_presets():
    status, health = _asgi_request("GET", "/api/health")
    assert status == 200
    assert health["status"] == "ok"
    assert health["pricing_skus"] >= 25
    assert "azure_seasonal" in health["available_presets"]

    status, cat = _asgi_request("GET", "/api/pricing/catalog", query_string="provider=aws")
    assert status == 200
    assert len(cat) >= 8
    assert all(item["provider"] == "aws" for item in cat)

    status, presets = _asgi_request("GET", "/api/workload/presets")
    assert status == 200
    assert len(presets) == 5

    status, trace = _asgi_request("GET", "/api/workload/presets/azure_flat")
    assert status == 200
    assert trace["hours"] == 720
    assert len(trace["points"]) == 720


def test_workload_upload_validation_and_custom_parse():
    csv_lines = ["timestamp,demand_vcpu"] + [
        f"2026-01-01 {h % 24:02d}:00:00,{60.0 + (h % 24):.2f}" for h in range(120)
    ]
    status, data = _asgi_request(
        "POST",
        "/api/workload/upload",
        json_body={"filename": "my_service.csv", "csv_content": "\n".join(csv_lines)},
    )
    assert status == 200
    assert data["trace_name"] == "my_service"
    assert data["hours"] == 120

    status_bad, _ = _asgi_request(
        "POST",
        "/api/workload/upload",
        json_body={"filename": "bad.csv", "csv_content": "col_a,col_b\n1,2\n"},
    )
    assert status_bad == 400

    billing_lines = ["timestamp,demand_vcpu,current_cost_usd,current_commit_vcpu,purchasing_option"] + [
        f"2026-01-01 {h % 24:02d}:00:00,{70.0 + (h % 24):.2f},3.20,80.0,reserved" for h in range(168)
    ]
    status_bill, bill_data = _asgi_request(
        "POST",
        "/api/workload/upload",
        json_body={"filename": "with_billing.csv", "csv_content": "\n".join(billing_lines)},
    )
    assert status_bill == 200
    assert bill_data["has_billing_columns"] is True
    assert bill_data["detected_weekly_cost_usd"] == 537.6
    assert bill_data["detected_commit_mean_vcpu"] == 80.0


def test_forecast_optimize_and_whatif_replay_endpoints():
    status, fc = _asgi_request(
        "POST",
        "/api/forecast",
        json_body={"trace_name": "azure_growing", "model_type": "lgbm", "test_hours": 168},
    )
    assert status == 200
    assert len(fc["points"]) == 168
    assert fc["explanation"] is not None
    assert "At quantile p50" in fc["explanation"]["narrative"]

    status, opt = _asgi_request(
        "POST",
        "/api/optimize",
        json_body={
            "trace_name": "azure_seasonal",
            "model_type": "lgbm",
            "provider": "aws",
            "instance_type": "m5.large",
            "term": "1yr",
            "allow_spot": True,
            "include_portfolio_lp": True,
            "include_multicloud": True,
        },
    )
    assert status == 200
    assert len(opt["action_cards"]) >= 3
    assert len(opt["policy_comparison"]) >= 5
    assert opt["multicloud_report"]["cheapest_provider"] in ("aws", "azure", "gcp")

    status, rep = _asgi_request(
        "POST",
        "/api/replay",
        json_body={
            "demand_series": list(np.linspace(50.0, 100.0, 24)),
            "commitment_vcpu": 70.0,
            "spot_vcpu": 10.0,
            "provider": "azure",
            "instance_type": "Standard_D2s_v5",
            "term": "1yr",
        },
    )
    assert status == 200
    assert rep["result"]["hours"] == 24
    assert len(rep["result"]["hourly_breakdown"]) == 24


def test_rightsizing_and_multicloud_endpoints():
    status, rs = _asgi_request(
        "POST",
        "/api/rightsizing/analyze",
        json_body={
            "source": "custom",
            "provider": "aws",
            "instance_type": "m5.xlarge",
            "telemetry_rows": [
                {"machine_id": "m1", "cpu_util_percent": 15.0, "mem_util_percent": 20.0}
                for _ in range(10)
            ],
        },
    )
    assert status == 200
    assert rs["oversized_count"] == 1
    assert rs["total_weekly_savings_usd"] > 0.0

    status, mc = _asgi_request(
        "POST",
        "/api/multicloud/compare",
        json_body={"trace_name": "azure_flat", "model_type": "lstm", "allow_spot": True},
    )
    assert status == 200
    assert len(mc["rankings"]) == 3


def test_optimize_with_custom_current_billing_and_enterprise_discount():
    status, res_fc = _asgi_request(
        "POST",
        "/api/optimize",
        json_body={
            "trace_name": "azure_seasonal",
            "model_type": "lstm",
            "provider": "aws",
            "instance_type": "m5.large",
            "term": "1yr",
            "current_strategy": "fixed_commit",
            "current_commit_vcpu": 100.0,
            "enterprise_discount_pct": 10.0,
            "include_portfolio_lp": False,
            "include_multicloud": False,
        },
    )
    assert status == 200
    assert res_fc["current_baseline_summary"] is not None
    assert res_fc["current_baseline_summary"]["source"] == "fixed_commit"
    assert res_fc["current_baseline_summary"]["enterprise_discount_pct"] == 10.0
    assert any(r["policy"] == "Your Current Setup" for r in res_fc["policy_comparison"])
    # 10% discount reduces m5.large On-Demand vCPU rate from 0.048 to 0.0432.
    assert abs(res_fc["rates_per_vcpu"]["on_demand"] - 0.0432) < 1e-5

    status_m, res_m = _asgi_request(
        "POST",
        "/api/optimize",
        json_body={
            "trace_name": "azure_seasonal",
            "model_type": "lstm",
            "provider": "aws",
            "instance_type": "m5.large",
            "term": "1yr",
            "current_strategy": "manual_spend",
            "current_weekly_spend_usd": 650.0,
            "include_portfolio_lp": False,
            "include_multicloud": False,
        },
    )
    assert status_m == 200
    assert res_m["current_baseline_summary"]["weekly_cost_usd"] == 650.0
    assert res_m["current_baseline_summary"]["savings_vs_current_usd"] > 100.0
