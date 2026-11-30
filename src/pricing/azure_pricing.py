"""
Module: azure_pricing
Purpose: Azure Retail Prices API adapter and local snapshot matcher for D/F/E-series VMs.
"""

from __future__ import annotations

import logging
from typing import Dict, Iterable, List, Optional

import requests

from src.pricing.catalog import BaseProviderPricingAdapter

logger = logging.getLogger(__name__)

AZURE_RETAIL_PRICES_URL = "https://prices.azure.com/api/retail/prices"
HOURS_1YR = 8760.0
HOURS_3YR = 26280.0


class AzurePricingAdapter(BaseProviderPricingAdapter):
    """Azure VM rate adapter with live refresh from the Azure Retail Prices REST API."""

    provider = "azure"
    default_region = "eastus"

    def fetch_live_prices(
        self,
        arm_sku_names: Optional[Iterable[str]] = None,
        region: Optional[str] = None,
        include_reservations: bool = True,
        timeout: int = 20,
    ) -> Dict[str, Dict[str, float]]:
        """
        Query the unauthenticated Azure Retail Prices REST API for Linux VM rates:
        - Consumption: On-Demand and Spot hourly prices.
        - Reservation (when include_reservations=True): 1-Year and 3-Year effective hourly rates.

        Updates matching entries in the in-memory catalog and falls back cleanly if offline.
        """
        target_region = region or self.region
        skus = list(arm_sku_names) if arm_sku_names is not None else [
            inst.instance_type for inst in self.list_instances(region=target_region)
        ]
        if not skus:
            return {}

        sku_filter = " or ".join(f"armSkuName eq '{sku}'" for sku in skus)
        updates: Dict[str, Dict[str, float]] = {}

        # 1. On-Demand + Spot consumption rates
        consumption_filter = (
            f"serviceName eq 'Virtual Machines' and armRegionName eq '{target_region}' "
            f"and priceType eq 'Consumption' and ({sku_filter})"
        )
        consumption_items = self._query_paginated(consumption_filter, timeout=timeout)
        for item in consumption_items:
            product_name = (item.get("productName") or "").lower()
            meter_name = (item.get("meterName") or "").lower()
            sku_name = item.get("armSkuName")
            unit_price = item.get("retailPrice")

            if not sku_name or unit_price is None or float(unit_price) <= 0.0:
                continue
            if "windows" in product_name or "low priority" in meter_name:
                continue

            entry = updates.setdefault(sku_name, {})
            if "spot" in meter_name:
                entry["spot_avg_hr"] = float(unit_price)
            else:
                entry["on_demand_hr"] = float(unit_price)

        # 2. 1-Year and 3-Year Reserved VM effective hourly rates
        if include_reservations and consumption_items:
            res_filter = (
                f"serviceName eq 'Virtual Machines' and armRegionName eq '{target_region}' "
                f"and priceType eq 'Reservation' and ({sku_filter})"
            )
            res_items = self._query_paginated(res_filter, timeout=timeout)
            for item in res_items:
                product_name = (item.get("productName") or "").lower()
                sku_name = item.get("armSkuName")
                term = (item.get("reservationTerm") or "").strip()
                unit_measure = (item.get("unitOfMeasure") or "").lower()
                retail_price = item.get("retailPrice")

                if not sku_name or retail_price is None or float(retail_price) <= 0.0:
                    continue
                if "windows" in product_name:
                    continue

                price = float(retail_price)
                current_od = updates.get(sku_name, {}).get("on_demand_hr")
                if current_od is None:
                    try:
                        current_od = self.get_instance(sku_name, region=target_region).on_demand_hr
                    except KeyError:
                        current_od = 1.0

                # Azure Retail Prices API commonly reports unitOfMeasure="1 Hour" even
                # when retailPrice is the full 1-Year or 3-Year term lump-sum.
                if term == "1 Year":
                    hourly = price if price < current_od else price / HOURS_1YR
                elif term == "3 Years":
                    hourly = price if price < current_od else price / HOURS_3YR
                else:
                    continue

                entry = updates.setdefault(sku_name, {})
                if term == "1 Year":
                    entry["commit_1yr_hr"] = min(entry.get("commit_1yr_hr", hourly), hourly)
                elif term == "3 Years":
                    entry["commit_3yr_hr"] = min(entry.get("commit_3yr_hr", hourly), hourly)

        if updates:
            self.apply_live_updates(updates, region=target_region)
        return updates

    def fetch_live_retail_prices(
        self,
        arm_sku_names: Optional[Iterable[str]] = None,
        region: Optional[str] = None,
        timeout: int = 20,
    ) -> Dict[str, Dict[str, float]]:
        """Backward-compatible alias for fetch_live_prices."""
        return self.fetch_live_prices(
            arm_sku_names=arm_sku_names,
            region=region,
            include_reservations=True,
            timeout=timeout,
        )

    def _query_paginated(self, odata_filter: str, timeout: int) -> List[dict]:
        """Fetch all pages from Azure Retail Prices REST API; return [] on network errors."""
        items: List[dict] = []
        next_url: Optional[str] = AZURE_RETAIL_PRICES_URL
        params: Optional[dict] = {"$filter": odata_filter}

        try:
            while next_url:
                resp = requests.get(next_url, params=params, timeout=timeout)
                resp.raise_for_status()
                payload = resp.json()
                items.extend(payload.get("Items", []))
                next_url = payload.get("NextPageLink")
                params = None
        except Exception as exc:
            logger.warning(
                "Azure live pricing lookup unavailable (%s); continuing with local snapshot.",
                exc,
            )
            return []

        return items
