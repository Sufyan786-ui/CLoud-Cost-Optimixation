"""
Unit tests for Layer 1: Multi-cloud pricing catalog, live fetchers, and AWS/Azure/GCP adapters.
"""

from unittest.mock import MagicMock, patch
import pytest

from src.pricing import (
    AWSPricingAdapter,
    AzurePricingAdapter,
    GCPPricingAdapter,
    InstancePricing,
    PricingCatalog,
    refresh_all_prices,
)


def _mock_json_response(payload):
    resp = MagicMock()
    resp.json.return_value = payload
    resp.raise_for_status.return_value = None
    return resp


def test_snapshot_loads_all_providers():
    catalog = PricingCatalog.load_snapshot()
    assert len(catalog) >= 25

    assert len(catalog.list_instances(provider="aws")) >= 8
    assert len(catalog.list_instances(provider="azure")) >= 8
    assert len(catalog.list_instances(provider="gcp")) >= 8


def test_default_config_instance_and_critical_fractile():
    catalog = PricingCatalog.load_snapshot()
    m5 = catalog.load_default_instance()
    assert m5.provider == "aws"
    assert m5.instance_type == "m5.large"
    assert m5.vcpu == 2

    rates_1yr = m5.rates_per_vcpu(term="1yr")
    rates_3yr = m5.rates_per_vcpu(term="3yr")

    assert pytest.approx(rates_1yr["on_demand"], rel=1e-6) == 0.048
    assert pytest.approx(rates_1yr["commit"], rel=1e-6) == 0.030
    assert pytest.approx(rates_1yr["critical_fractile"], rel=1e-6) == 0.375
    assert rates_3yr["critical_fractile"] > rates_1yr["critical_fractile"]


def test_effective_spot_cost_penalizes_interruptions():
    catalog = PricingCatalog.load_snapshot()
    m5 = catalog.get_instance("aws", "m5.large")
    eff_spot = m5.effective_spot_per_vcpu(migration_penalty_fraction=0.25)
    assert eff_spot > m5.spot_per_vcpu
    assert eff_spot < m5.on_demand_per_vcpu


def test_instance_pricing_validation_rejects_invalid_rates():
    with pytest.raises(ValueError, match="commit_1yr_hr"):
        InstancePricing(
            provider="aws",
            region="us-east-1",
            instance_type="bad.large",
            family_category="general_purpose",
            vcpu=2,
            memory_gb=8.0,
            on_demand_hr=0.10,
            commit_1yr_hr=0.12,
            commit_3yr_hr=0.05,
            spot_avg_hr=0.03,
            spot_interruption_rate=0.05,
        )


def test_find_equivalents_returns_all_three_clouds():
    catalog = PricingCatalog.load_snapshot()
    eq = catalog.find_equivalents(min_vcpu=4, min_memory_gb=16.0, family_category="general_purpose")
    assert set(eq.keys()) == {"aws", "azure", "gcp"}
    assert eq["aws"][0].instance_type == "m5.xlarge"
    assert eq["azure"][0].instance_type == "Standard_D4s_v5"
    assert eq["gcp"][0].instance_type == "e2-standard-4"


def test_aws_compute_vs_instance_savings_plan():
    aws = AWSPricingAdapter()
    assert len(aws.list_family("m5")) == 4

    inst_sp = aws.savings_plan_rates_per_vcpu("m5.large", term="1yr", plan_type="ec2_instance_sp")
    comp_sp = aws.savings_plan_rates_per_vcpu("m5.large", term="1yr", plan_type="compute_sp")
    assert comp_sp["commit"] > inst_sp["commit"]
    assert comp_sp["critical_fractile"] < inst_sp["critical_fractile"]


def test_aws_live_pricing_fetch_vantage_and_spot_advisor():
    aws = AWSPricingAdapter()
    vantage_payload = [
        {
            "instance_type": "m5.large",
            "pricing": {
                "us-east-1": {
                    "linux": {
                        "ondemand": "0.100",
                        "reserved": {
                            "yrTerm1Standard.noUpfront": "0.062",
                            "yrTerm3Standard.noUpfront": "0.043",
                        },
                    }
                }
            },
        }
    ]
    spot_advisor_payload = {
        "spot_advisor": {
            "us-east-1": {
                "Linux": {
                    "m5.large": {"s": 65, "r": 1},
                }
            }
        }
    }

    def fake_get(url, **kwargs):
        if "spot-advisor" in url:
            return _mock_json_response(spot_advisor_payload)
        return _mock_json_response(vantage_payload)

    with patch("src.pricing.aws_pricing.requests.get", side_effect=fake_get):
        updates = aws.fetch_live_prices(instance_types=["m5.large"])

    assert "m5.large" in updates
    m5 = aws.get_instance("m5.large")
    assert m5.on_demand_hr == 0.100
    assert m5.commit_1yr_hr == 0.062
    assert m5.commit_3yr_hr == 0.043
    assert pytest.approx(m5.spot_avg_hr, rel=1e-4) == 0.035
    assert m5.spot_interruption_rate == 0.075


def test_azure_live_pricing_consumption_and_reservations():
    azure = AzurePricingAdapter()
    baseline_od = azure.get_instance("Standard_D2s_v5").on_demand_hr

    with patch("src.pricing.azure_pricing.requests.get", side_effect=OSError("offline")):
        assert azure.fetch_live_retail_prices(arm_sku_names=["Standard_D2s_v5"]) == {}
        assert azure.get_instance("Standard_D2s_v5").on_demand_hr == baseline_od

    consumption_resp = _mock_json_response(
        {
            "Items": [
                {
                    "armSkuName": "Standard_D2s_v5",
                    "productName": "Virtual Machines Dv5 Series",
                    "meterName": "D2s v5",
                    "retailPrice": 0.102,
                },
                {
                    "armSkuName": "Standard_D2s_v5",
                    "productName": "Virtual Machines Dv5 Series",
                    "meterName": "D2s v5 Spot",
                    "retailPrice": 0.031,
                },
            ]
        }
    )
    reservation_resp = _mock_json_response(
        {
            "Items": [
                {
                    "armSkuName": "Standard_D2s_v5",
                    "productName": "Virtual Machines Dv5 Series",
                    "unitOfMeasure": "1 Hour",
                    "reservationTerm": "1 Year",
                    "retailPrice": 0.059,
                },
                {
                    "armSkuName": "Standard_D2s_v5",
                    "productName": "Virtual Machines Dv5 Series",
                    "unitOfMeasure": "3 Years",
                    "reservationTerm": "3 Years",
                    "retailPrice": 26280.0 * 0.038,
                },
            ]
        }
    )

    with patch("src.pricing.azure_pricing.requests.get", side_effect=[consumption_resp, reservation_resp]):
        updates = azure.fetch_live_prices(arm_sku_names=["Standard_D2s_v5"])

    assert updates["Standard_D2s_v5"]["on_demand_hr"] == 0.102
    d2 = azure.get_instance("Standard_D2s_v5")
    assert d2.on_demand_hr == 0.102
    assert d2.spot_avg_hr == 0.031
    assert d2.commit_1yr_hr == 0.059
    assert pytest.approx(d2.commit_3yr_hr, rel=1e-4) == 0.038


def test_gcp_sustained_use_and_live_fetch():
    gcp = GCPPricingAdapter()
    e2 = gcp.get_instance("e2-standard-4")
    n2 = gcp.get_instance("n2-standard-4")

    assert gcp.sustained_use_rate_hr("e2-standard-4", monthly_utilization=1.0) == e2.on_demand_hr
    assert gcp.sustained_use_rate_hr("n2-standard-4", monthly_utilization=0.20) == n2.on_demand_hr
    assert pytest.approx(gcp.sustained_use_rate_hr("n2-standard-4", monthly_utilization=1.0), rel=1e-6) == (
        n2.on_demand_hr * 0.80
    )

    vantage_gcp = [
        {
            "instance_type": "e2-standard-2",
            "pricing": {
                "us-central1": {
                    "linux": {
                        "ondemand": "0.068",
                        "spot": "0.041",
                        "cud_1yr": "0.043",
                        "cud_3yr": "0.031",
                    }
                }
            },
        }
    ]
    with patch("src.pricing.gcp_pricing.requests.get", return_value=_mock_json_response(vantage_gcp)):
        updates = gcp.fetch_live_prices(instance_types=["e2-standard-2"])

    assert "e2-standard-2" in updates
    e2_2 = gcp.get_instance("e2-standard-2")
    assert e2_2.on_demand_hr == 0.068
    assert e2_2.spot_avg_hr == 0.041
    assert e2_2.commit_1yr_hr == 0.043
    assert e2_2.commit_3yr_hr == 0.031


def test_refresh_all_prices_persists_to_temp_snapshot(tmp_path):
    snapshot_copy = tmp_path / "snapshot.json"
    PricingCatalog.load_snapshot().save_snapshot(snapshot_copy)

    with (
        patch("src.pricing.aws_pricing.requests.get", side_effect=OSError("offline")),
        patch("src.pricing.azure_pricing.requests.get", side_effect=OSError("offline")),
        patch("src.pricing.gcp_pricing.requests.get", side_effect=OSError("offline")),
    ):
        summary = refresh_all_prices(snapshot_path=snapshot_copy, save=True)

    assert summary == {"aws": 0, "azure": 0, "gcp": 0}
    reloaded = PricingCatalog.load_snapshot(snapshot_copy)
    assert len(reloaded) >= 25
