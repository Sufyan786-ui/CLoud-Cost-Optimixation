"""
Module: aws_pricing
Purpose: AWS EC2 pricing adapter (On-Demand, 1-yr / 3-yr Savings Plans, and Spot rates)
         with live retrieval from AWS Spot Advisor, Vantage EC2 catalog, or AWS Bulk API.
"""

from __future__ import annotations

import logging
from typing import Dict, Iterable, List, Literal, Optional

import requests

from src.pricing.catalog import (
    BaseProviderPricingAdapter,
    CommitmentTerm,
    InstancePricing,
)

logger = logging.getLogger(__name__)

AWSPlanType = Literal["ec2_instance_sp", "compute_sp"]

# Compute Savings Plans trade ~7% of the Instance SP discount for cross-family/region flexibility.
COMPUTE_SP_SAVINGS_CAPTURE = 0.93

AWS_SPOT_ADVISOR_URL = "https://spot-bid-advisor.s3.amazonaws.com/spot-advisor-data.json"
VANTAGE_AWS_INSTANCES_URL = "https://instances.vantage.sh/instances.json"
AWS_EC2_BULK_URL_TEMPLATE = (
    "https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonEC2/current/{region}/index.json"
)

# Midpoint probability per AWS Spot Advisor interruption bucket (0..4).
SPOT_BUCKET_PROBABILITY = {
    0: 0.030,  # < 5%
    1: 0.075,  # 5 - 10%
    2: 0.125,  # 10 - 15%
    3: 0.175,  # 15 - 20%
    4: 0.250,  # > 20%
}


def _safe_float(val: object) -> Optional[float]:
    try:
        num = float(val)  # type: ignore[arg-type]
        return num if num > 0.0 else None
    except (TypeError, ValueError):
        return None


class AWSPricingAdapter(BaseProviderPricingAdapter):
    """AWS EC2 rate adapter for On-Demand, Savings Plans, and live Spot pricing."""

    provider = "aws"
    default_region = "us-east-1"

    def list_family(
        self,
        family_prefix: str,
        region: Optional[str] = None,
    ) -> List[InstancePricing]:
        """List all AWS instance sizes belonging to a family prefix (e.g., 'm5', 'c5', 'r5')."""
        prefix = f"{family_prefix.lower()}."
        return [
            inst for inst in self.list_instances(region=region)
            if inst.instance_type.lower().startswith(prefix)
        ]

    def savings_plan_rates_per_vcpu(
        self,
        instance_type: str,
        term: CommitmentTerm = "1yr",
        plan_type: AWSPlanType = "ec2_instance_sp",
        region: Optional[str] = None,
    ) -> Dict[str, float]:
        """
        Return per-vCPU rates adjusted for AWS Savings Plan type.

        - 'ec2_instance_sp': Full family-locked Savings Plan discount from catalog.
        - 'compute_sp': Cross-family flexible Compute Savings Plan (~93% of Instance SP savings).
        """
        inst = self.get_instance(instance_type, region=region)
        rates = inst.rates_per_vcpu(term=term)

        if plan_type == "ec2_instance_sp":
            return rates
        if plan_type != "compute_sp":
            raise ValueError(f"Unsupported AWS plan_type '{plan_type}'.")

        o_vcpu = rates["on_demand"]
        instance_sp_savings = o_vcpu - rates["commit"]
        compute_sp_commit = o_vcpu - (instance_sp_savings * COMPUTE_SP_SAVINGS_CAPTURE)
        ratio = compute_sp_commit / o_vcpu

        return {
            **rates,
            "commit": compute_sp_commit,
            "rate_ratio": ratio,
            "critical_fractile": max(0.0, min(1.0, 1.0 - ratio)),
            "discount_pct": (1.0 - ratio) * 100.0,
        }

    def fetch_live_prices(
        self,
        instance_types: Optional[Iterable[str]] = None,
        region: Optional[str] = None,
        use_aws_bulk_api: bool = False,
        timeout: int = 30,
    ) -> Dict[str, Dict[str, float]]:
        """
        Fetch latest AWS EC2 On-Demand, 1-Yr/3-Yr commitment, Spot price, and Spot
        interruption rates without authentication, updating the in-memory catalog.
        """
        target_region = region or self.region
        targets = set(instance_types) if instance_types is not None else {
            inst.instance_type for inst in self.list_instances(region=target_region)
        }
        if not targets:
            return {}

        updates: Dict[str, Dict[str, float]] = {}

        if use_aws_bulk_api:
            self._fetch_from_aws_bulk_api(targets, target_region, updates, timeout=max(timeout, 90))
        else:
            self._fetch_from_vantage_ec2(targets, target_region, updates, timeout=timeout)

        self._fetch_from_spot_advisor(targets, target_region, updates, timeout=timeout)
        if updates:
            self.apply_live_updates(updates, region=target_region)
        return updates

    def _fetch_from_vantage_ec2(
        self,
        targets: set[str],
        region: str,
        updates: Dict[str, Dict[str, float]],
        timeout: int,
    ) -> None:
        try:
            resp = requests.get(VANTAGE_AWS_INSTANCES_URL, timeout=timeout)
            resp.raise_for_status()
            rows = resp.json()
        except Exception as exc:
            logger.warning("AWS Vantage EC2 feed unavailable (%s).", exc)
            return

        if not isinstance(rows, list):
            return

        for item in rows:
            itype = item.get("instance_type")
            if itype not in targets:
                continue
            region_pricing = (item.get("pricing") or {}).get(region, {})
            linux_pricing = region_pricing.get("linux") or {}
            if not isinstance(linux_pricing, dict):
                continue

            entry = updates.setdefault(itype, {})
            od = _safe_float(linux_pricing.get("ondemand"))
            if od is not None:
                entry["on_demand_hr"] = od

            reserved = linux_pricing.get("reserved") or {}
            if isinstance(reserved, dict):
                r1 = _safe_float(
                    reserved.get("yrTerm1Standard.noUpfront")
                    or reserved.get("yrTerm1NoUpfront")
                    or reserved.get("yrTerm1Convertible.noUpfront")
                )
                r3 = _safe_float(
                    reserved.get("yrTerm3Standard.noUpfront")
                    or reserved.get("yrTerm3NoUpfront")
                    or reserved.get("yrTerm3Convertible.noUpfront")
                )
                if r1 is not None:
                    entry["commit_1yr_hr"] = r1
                if r3 is not None:
                    entry["commit_3yr_hr"] = r3

            spot = _safe_float(linux_pricing.get("spot_min") or linux_pricing.get("spot_max"))
            if spot is not None:
                entry["spot_avg_hr"] = spot

    def _fetch_from_aws_bulk_api(
        self,
        targets: set[str],
        region: str,
        updates: Dict[str, Dict[str, float]],
        timeout: int,
    ) -> None:
        url = AWS_EC2_BULK_URL_TEMPLATE.format(region=region)
        try:
            resp = requests.get(url, timeout=timeout)
            resp.raise_for_status()
            payload = resp.json()
        except Exception as exc:
            logger.warning("AWS EC2 Bulk API unavailable (%s).", exc)
            return

        products = payload.get("products", {})
        terms = payload.get("terms", {})
        od_terms = terms.get("OnDemand", {})
        res_terms = terms.get("Reserved", {})

        sku_to_itype: Dict[str, str] = {}
        for sku, prod in products.items():
            attrs = prod.get("attributes", {})
            itype = attrs.get("instanceType")
            if (
                itype in targets
                and attrs.get("operatingSystem") == "Linux"
                and attrs.get("tenancy") == "Shared"
                and attrs.get("preInstalledSw") == "NA"
                and attrs.get("capacitystatus") == "Used"
            ):
                sku_to_itype[sku] = itype

        for sku, itype in sku_to_itype.items():
            entry = updates.setdefault(itype, {})
            for offer in od_terms.get(sku, {}).values():
                for dim in offer.get("priceDimensions", {}).values():
                    price = _safe_float((dim.get("pricePerUnit") or {}).get("USD"))
                    if price is not None:
                        entry["on_demand_hr"] = price

            for offer in res_terms.get(sku, {}).values():
                t_attrs = offer.get("termAttributes", {})
                if t_attrs.get("PurchaseOption") != "No Upfront":
                    continue
                if t_attrs.get("OfferingClass") not in ("standard", "convertible"):
                    continue
                lease = t_attrs.get("LeaseContractLength")
                for dim in offer.get("priceDimensions", {}).values():
                    if dim.get("unit") != "Hrs":
                        continue
                    price = _safe_float((dim.get("pricePerUnit") or {}).get("USD"))
                    if price is None:
                        continue
                    if lease == "1yr":
                        entry["commit_1yr_hr"] = min(entry.get("commit_1yr_hr", price), price)
                    elif lease == "3yr":
                        entry["commit_3yr_hr"] = min(entry.get("commit_3yr_hr", price), price)

    def _fetch_from_spot_advisor(
        self,
        targets: set[str],
        region: str,
        updates: Dict[str, Dict[str, float]],
        timeout: int,
    ) -> None:
        try:
            resp = requests.get(AWS_SPOT_ADVISOR_URL, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            logger.warning("AWS Spot Advisor feed unavailable (%s).", exc)
            return

        region_linux = ((data.get("spot_advisor") or {}).get(region) or {}).get("Linux") or {}
        for itype in targets:
            info = region_linux.get(itype)
            if not isinstance(info, dict):
                continue

            entry = updates.setdefault(itype, {})
            bucket = info.get("r")
            if bucket in SPOT_BUCKET_PROBABILITY:
                entry["spot_interruption_rate"] = SPOT_BUCKET_PROBABILITY[bucket]

            savings_pct = info.get("s")
            if savings_pct is not None:
                od_hr = entry.get("on_demand_hr")
                if od_hr is None:
                    try:
                        od_hr = self.get_instance(itype, region=region).on_demand_hr
                    except KeyError:
                        od_hr = None
                if od_hr is not None:
                    entry["spot_avg_hr"] = round(od_hr * (1.0 - float(savings_pct) / 100.0), 6)
