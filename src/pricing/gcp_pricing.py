"""
Module: gcp_pricing
Purpose: Google Cloud Compute Engine pricing adapter for e2/n2/c2 instances with
         live retrieval via GCP Cloud Billing Catalog API (with API key) or
         Vantage public GCP instance catalog (keyless).
"""

from __future__ import annotations

import logging
import os
from typing import Dict, Iterable, Optional

import requests

from src.pricing.catalog import BaseProviderPricingAdapter

logger = logging.getLogger(__name__)

GCP_BILLING_SKUS_URL = "https://cloudbilling.googleapis.com/v1/services/6F81-5844-456A/skus"
VANTAGE_GCP_INSTANCES_URL = "https://instances.vantage.sh/gcp/instances.json"


def _safe_float(val: object) -> Optional[float]:
    try:
        num = float(val)  # type: ignore[arg-type]
        return num if num > 0.0 else None
    except (TypeError, ValueError):
        return None


def _extract_vantage_gcp_rates(pricing_block: dict) -> Dict[str, float]:
    """Normalize Vantage GCP pricing fields across common nested schemas."""
    rates: Dict[str, float] = {}
    if not isinstance(pricing_block, dict):
        return rates

    linux = pricing_block.get("linux") if "linux" in pricing_block else pricing_block
    if not isinstance(linux, dict):
        return rates

    od = _safe_float(linux.get("ondemand"))
    if od is not None:
        rates["on_demand_hr"] = od

    spot = _safe_float(linux.get("spot") or linux.get("preemptible") or linux.get("spot_min"))
    if spot is not None:
        rates["spot_avg_hr"] = spot

    # Vantage GCP CUD fields may sit directly under linux or under a 'reserved' / 'cud' dict.
    cud_block = linux.get("reserved") or linux.get("cud") or linux
    if isinstance(cud_block, dict):
        r1 = _safe_float(
            cud_block.get("yrTerm1")
            or cud_block.get("cud_1yr")
            or cud_block.get("1yr")
            or cud_block.get("yrTerm1Standard.noUpfront")
        )
        r3 = _safe_float(
            cud_block.get("yrTerm3")
            or cud_block.get("cud_3yr")
            or cud_block.get("3yr")
            or cud_block.get("yrTerm3Standard.noUpfront")
        )
        if r1 is not None:
            rates["commit_1yr_hr"] = r1
        if r3 is not None:
            rates["commit_3yr_hr"] = r3

    return rates


class GCPPricingAdapter(BaseProviderPricingAdapter):
    """GCP Compute Engine rate adapter supporting CUDs, Spot VMs, SUD, and live fetch."""

    provider = "gcp"
    default_region = "us-central1"

    def sustained_use_rate_hr(
        self,
        instance_type: str,
        monthly_utilization: float = 1.0,
        region: Optional[str] = None,
    ) -> float:
        """
        Compute effective On-Demand hourly rate including GCP Sustained Use Discount (SUD).

        - E2 series: No SUD (base list price is already discounted).
        - N2 / C2 series: Up to 20% automatic discount at 100% monthly utilization,
          phased in linearly above 25% monthly runtime.
        """
        if not (0.0 <= monthly_utilization <= 1.0):
            raise ValueError(f"monthly_utilization must be in [0, 1], got {monthly_utilization}")

        inst = self.get_instance(instance_type, region=region)
        if inst.instance_type.lower().startswith("e2-"):
            return inst.on_demand_hr

        if monthly_utilization <= 0.25:
            sud_discount = 0.0
        else:
            sud_discount = 0.20 * ((monthly_utilization - 0.25) / 0.75)

        return inst.on_demand_hr * (1.0 - sud_discount)

    def fetch_live_prices(
        self,
        instance_types: Optional[Iterable[str]] = None,
        region: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout: int = 30,
    ) -> Dict[str, Dict[str, float]]:
        """
        Fetch latest GCP Compute Engine rates and update the in-memory catalog.

        - If `api_key` (or `GCP_BILLING_API_KEY` env var) is provided, queries the official
          Google Cloud Billing Catalog API (`cloudbilling.googleapis.com`).
        - Otherwise, queries Vantage's public GCP catalog (`instances.vantage.sh/gcp/instances.json`),
          falling back cleanly to the local snapshot if offline.
        """
        target_region = region or self.region
        targets = set(instance_types) if instance_types is not None else {
            inst.instance_type for inst in self.list_instances(region=target_region)
        }
        if not targets:
            return {}

        key = api_key or os.environ.get("GCP_BILLING_API_KEY")
        updates: Dict[str, Dict[str, float]] = {}

        if key:
            self._fetch_from_cloud_billing_api(targets, target_region, key, updates, timeout=timeout)

        if not updates:
            self._fetch_from_vantage_gcp(targets, target_region, updates, timeout=timeout)

        if updates:
            self.apply_live_updates(updates, region=target_region)
        return updates

    def _fetch_from_vantage_gcp(
        self,
        targets: set[str],
        region: str,
        updates: Dict[str, Dict[str, float]],
        timeout: int,
    ) -> None:
        try:
            resp = requests.get(VANTAGE_GCP_INSTANCES_URL, timeout=timeout)
            resp.raise_for_status()
            rows = resp.json()
        except Exception as exc:
            logger.warning("GCP Vantage feed unavailable (%s); continuing with local snapshot.", exc)
            return

        if not isinstance(rows, list):
            return

        for item in rows:
            itype = item.get("instance_type") or item.get("name")
            if itype not in targets:
                continue
            region_pricing = (item.get("pricing") or {}).get(region)
            extracted = _extract_vantage_gcp_rates(region_pricing)
            if extracted:
                updates[itype] = extracted

    def _fetch_from_cloud_billing_api(
        self,
        targets: set[str],
        region: str,
        api_key: str,
        updates: Dict[str, Dict[str, float]],
        timeout: int,
    ) -> None:
        """
        Compute live VM hourly prices from Google Cloud Billing Catalog Core + RAM SKUs.
        """
        # Map family prefix -> {usage_bucket: {"core": rate, "ram": rate}}
        family_rates: Dict[str, Dict[str, Dict[str, float]]] = {}
        page_token: Optional[str] = None

        try:
            while True:
                params = {"key": api_key, "pageSize": 5000}
                if page_token:
                    params["pageToken"] = page_token
                resp = requests.get(GCP_BILLING_SKUS_URL, params=params, timeout=timeout)
                resp.raise_for_status()
                payload = resp.json()

                for sku in payload.get("skus", []):
                    if region not in (sku.get("serviceRegions") or []):
                        continue
                    cat = sku.get("category") or {}
                    if cat.get("resourceFamily") != "Compute":
                        continue

                    desc = (sku.get("description") or "").lower()
                    usage_type = (cat.get("usageType") or "").lower()
                    family = self._detect_family_from_description(desc)
                    if family is None:
                        continue

                    component = "core" if ("core" in desc or "vcpu" in desc) else ("ram" if "ram" in desc else None)
                    if component is None:
                        continue

                    bucket = self._map_gcp_usage_bucket(usage_type)
                    if bucket is None:
                        continue

                    price = self._extract_sku_unit_price(sku)
                    if price is None:
                        continue

                    family_rates.setdefault(family, {}).setdefault(bucket, {})[component] = price

                page_token = payload.get("nextPageToken")
                if not page_token:
                    break
        except Exception as exc:
            logger.warning("GCP Cloud Billing API request failed (%s).", exc)
            return

        for itype in targets:
            try:
                inst = self.get_instance(itype, region=region)
            except KeyError:
                continue

            prefix = itype.split("-", 1)[0].lower()
            rates_by_bucket = family_rates.get(prefix, {})
            entry: Dict[str, float] = {}
            for bucket, field_name in (
                ("ondemand", "on_demand_hr"),
                ("commit_1yr", "commit_1yr_hr"),
                ("commit_3yr", "commit_3yr_hr"),
                ("spot", "spot_avg_hr"),
            ):
                comp = rates_by_bucket.get(bucket, {})
                if "core" in comp and "ram" in comp:
                    entry[field_name] = round(inst.vcpu * comp["core"] + inst.memory_gb * comp["ram"], 6)
            if entry:
                updates[itype] = entry

    @staticmethod
    def _detect_family_from_description(desc: str) -> Optional[str]:
        if "e2 instance" in desc:
            return "e2"
        if "n2 instance" in desc and "highmem" not in desc:
            return "n2"
        if "compute optimized" in desc or "c2 instance" in desc:
            return "c2"
        return None

    @staticmethod
    def _map_gcp_usage_bucket(usage_type: str) -> Optional[str]:
        if usage_type == "ondemand":
            return "ondemand"
        if usage_type in ("preemptible", "spot"):
            return "spot"
        if "commit1yr" in usage_type:
            return "commit_1yr"
        if "commit3yr" in usage_type:
            return "commit_3yr"
        return None

    @staticmethod
    def _extract_sku_unit_price(sku: dict) -> Optional[float]:
        pricing_info = sku.get("pricingInfo") or []
        if not pricing_info:
            return None
        expr = pricing_info[0].get("pricingExpression") or {}
        tiered = expr.get("tieredRates") or []
        if not tiered:
            return None
        unit_price = tiered[-1].get("unitPrice") or {}
        units = float(unit_price.get("units", 0))
        nanos = float(unit_price.get("nanos", 0)) / 1e9
        total = units + nanos
        return total if total > 0.0 else None
