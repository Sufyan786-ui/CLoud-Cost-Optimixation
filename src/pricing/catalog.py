"""
Module: catalog
Purpose: Unified multi-cloud pricing catalog schema and loader for offline price snapshots.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Literal, Optional

import pandas as pd
from pydantic import BaseModel, Field, model_validator
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SNAPSHOT_PATH = PROJECT_ROOT / "data" / "pricing" / "cloud_pricing_snapshot.json"
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"

ProviderName = Literal["aws", "azure", "gcp"]
FamilyCategory = Literal["general_purpose", "compute_optimized", "memory_optimized"]
CommitmentTerm = Literal["1yr", "3yr"]


class InstancePricing(BaseModel):
    """Normalized hourly pricing and hardware specification for a single cloud VM SKU."""

    provider: ProviderName
    region: str
    instance_type: str
    family_category: FamilyCategory
    vcpu: int = Field(..., gt=0)
    memory_gb: float = Field(..., gt=0.0)
    arch: str = "x86_64"
    os: str = "Linux"
    on_demand_hr: float = Field(..., gt=0.0)
    commit_1yr_hr: float = Field(..., gt=0.0)
    commit_3yr_hr: float = Field(..., gt=0.0)
    spot_avg_hr: float = Field(..., gt=0.0)
    spot_interruption_rate: float = Field(..., ge=0.0, le=1.0)
    spot_price_volatility: float = Field(0.15, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_rate_ordering(self) -> "InstancePricing":
        if self.commit_1yr_hr > self.on_demand_hr:
            raise ValueError(
                f"{self.instance_type}: commit_1yr_hr ({self.commit_1yr_hr}) "
                f"cannot exceed on_demand_hr ({self.on_demand_hr})."
            )
        if self.commit_3yr_hr > self.commit_1yr_hr:
            raise ValueError(
                f"{self.instance_type}: commit_3yr_hr ({self.commit_3yr_hr}) "
                f"cannot exceed commit_1yr_hr ({self.commit_1yr_hr})."
            )
        if self.spot_avg_hr > self.on_demand_hr:
            raise ValueError(
                f"{self.instance_type}: spot_avg_hr ({self.spot_avg_hr}) "
                f"cannot exceed on_demand_hr ({self.on_demand_hr})."
            )
        return self

    def commit_rate_hr(self, term: CommitmentTerm = "1yr") -> float:
        """Return hourly commitment rate ($/hr) for the requested term."""
        if term == "1yr":
            return self.commit_1yr_hr
        if term == "3yr":
            return self.commit_3yr_hr
        raise ValueError(f"Unsupported commitment term '{term}'. Expected '1yr' or '3yr'.")

    @property
    def on_demand_per_vcpu(self) -> float:
        return self.on_demand_hr / self.vcpu

    @property
    def spot_per_vcpu(self) -> float:
        return self.spot_avg_hr / self.vcpu

    def commit_per_vcpu(self, term: CommitmentTerm = "1yr") -> float:
        return self.commit_rate_hr(term) / self.vcpu

    def critical_fractile(self, term: CommitmentTerm = "1yr") -> float:
        """
        Compute the Newsvendor critical fractile: q* = 1 - r / o.
        Represents the optimal demand percentile at which to size commitments.
        """
        ratio = self.commit_rate_hr(term) / self.on_demand_hr
        return max(0.0, min(1.0, 1.0 - ratio))

    def discount_pct(self, term: CommitmentTerm = "1yr") -> float:
        """Percentage savings of committed rate relative to On-Demand."""
        return (1.0 - self.commit_rate_hr(term) / self.on_demand_hr) * 100.0

    def effective_spot_per_vcpu(self, migration_penalty_fraction: float = 0.25) -> float:
        """
        Risk-adjusted expected Spot cost per vCPU-hour accounting for interruptions.

        When interrupted (probability p_int), workload falls back to On-Demand plus
        a cold-start / re-provisioning penalty expressed as a fraction of On-Demand.
        """
        p_int = self.spot_interruption_rate
        fallback_rate = self.on_demand_per_vcpu * (1.0 + migration_penalty_fraction)
        return self.spot_per_vcpu * (1.0 - p_int) + fallback_rate * p_int

    def rates_per_vcpu(self, term: CommitmentTerm = "1yr") -> Dict[str, float]:
        """Return normalized per-vCPU rates and Newsvendor parameters."""
        r_vcpu = self.commit_per_vcpu(term)
        o_vcpu = self.on_demand_per_vcpu
        return {
            "on_demand": o_vcpu,
            "commit": r_vcpu,
            "spot": self.spot_per_vcpu,
            "spot_interruption_rate": self.spot_interruption_rate,
            "spot_volatility": self.spot_price_volatility,
            "rate_ratio": r_vcpu / o_vcpu,
            "critical_fractile": self.critical_fractile(term),
            "discount_pct": self.discount_pct(term),
        }


class PricingCatalog:
    """Central multi-cloud price book supporting lookup, filtering, and persistence."""

    def __init__(self, instances: Optional[Iterable[InstancePricing]] = None) -> None:
        self._instances: Dict[tuple[str, str, str], InstancePricing] = {}
        if instances is not None:
            for item in instances:
                self.upsert(item)

    @classmethod
    def load_snapshot(cls, path: Optional[Path] = None) -> "PricingCatalog":
        """Load a multi-cloud pricing catalog from a JSON snapshot file."""
        snapshot_path = Path(path) if path is not None else DEFAULT_SNAPSHOT_PATH
        if not snapshot_path.exists():
            raise FileNotFoundError(f"Pricing snapshot not found at: {snapshot_path}")

        with snapshot_path.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)

        raw_instances = payload["instances"] if isinstance(payload, dict) else payload
        parsed = [InstancePricing.model_validate(entry) for entry in raw_instances]
        return cls(parsed)

    def save_snapshot(
        self,
        path: Optional[Path] = None,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Persist current catalog entries to a JSON snapshot file."""
        target = Path(path) if path is not None else DEFAULT_SNAPSHOT_PATH
        target.parent.mkdir(parents=True, exist_ok=True)
        metadata: Dict[str, Any] = {
            "version": "1.0.0",
            "currency": "USD",
            "os": "Linux",
            "arch": "x86_64",
            "last_updated_utc": datetime.now(timezone.utc).isoformat(),
            "count": len(self._instances),
        }
        if extra_metadata:
            metadata.update(extra_metadata)
        payload = {
            "metadata": metadata,
            "instances": [inst.model_dump() for inst in self.list_instances()],
        }
        with target.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        return target

    def upsert(self, instance: InstancePricing) -> None:
        """Insert or update an instance pricing entry keyed by (provider, region, instance_type)."""
        key = (instance.provider.lower(), instance.region, instance.instance_type)
        self._instances[key] = instance

    def get_instance(
        self,
        provider: ProviderName,
        instance_type: str,
        region: Optional[str] = None,
    ) -> InstancePricing:
        """Retrieve a specific VM SKU from the catalog."""
        prov = provider.lower()
        if region is not None:
            key = (prov, region, instance_type)
            if key in self._instances:
                return self._instances[key]
            raise KeyError(f"No pricing entry for provider={prov}, region={region}, instance={instance_type}")

        matches = [
            inst for (p, _, itype), inst in self._instances.items()
            if p == prov and itype == instance_type
        ]
        if not matches:
            raise KeyError(f"No pricing entry for provider={prov}, instance={instance_type}")
        return matches[0]

    def list_instances(
        self,
        provider: Optional[ProviderName] = None,
        region: Optional[str] = None,
        family_category: Optional[FamilyCategory] = None,
        min_vcpu: Optional[int] = None,
        min_memory_gb: Optional[float] = None,
        arch: Optional[str] = None,
    ) -> List[InstancePricing]:
        """Filter catalog entries by provider, region, family category, or hardware minimums."""
        results: List[InstancePricing] = []
        for inst in self._instances.values():
            if provider and inst.provider != provider.lower():
                continue
            if region and inst.region != region:
                continue
            if family_category and inst.family_category != family_category:
                continue
            if min_vcpu is not None and inst.vcpu < min_vcpu:
                continue
            if min_memory_gb is not None and inst.memory_gb < min_memory_gb:
                continue
            if arch and inst.arch != arch:
                continue
            results.append(inst)

        return sorted(results, key=lambda x: (x.provider, x.vcpu, x.on_demand_hr))

    def find_equivalents(
        self,
        min_vcpu: int,
        min_memory_gb: float,
        family_category: Optional[FamilyCategory] = None,
        arch: str = "x86_64",
    ) -> Dict[str, List[InstancePricing]]:
        """
        Find comparable VM SKUs meeting minimum hardware specs grouped by provider.
        Sorted cheapest On-Demand first within each provider.
        """
        candidates = self.list_instances(
            family_category=family_category,
            min_vcpu=min_vcpu,
            min_memory_gb=min_memory_gb,
            arch=arch,
        )
        grouped: Dict[str, List[InstancePricing]] = {}
        for inst in candidates:
            grouped.setdefault(inst.provider, []).append(inst)
        for prov in grouped:
            grouped[prov].sort(key=lambda x: (x.on_demand_hr, x.vcpu, x.memory_gb))
        return grouped

    def get_rates_per_vcpu(
        self,
        provider: ProviderName,
        instance_type: str,
        term: CommitmentTerm = "1yr",
        region: Optional[str] = None,
    ) -> Dict[str, float]:
        """Convenience lookup returning normalized $/vCPU-hr rates for simulation and optimization."""
        return self.get_instance(provider, instance_type, region=region).rates_per_vcpu(term=term)

    def load_default_instance(self, config_path: Optional[Path] = None) -> InstancePricing:
        """Load the default provider/region/instance configured in configs/config.yaml."""
        cfg_file = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
        if cfg_file.exists():
            with cfg_file.open("r", encoding="utf-8") as fh:
                cfg = yaml.safe_load(fh) or {}
            pricing_cfg = cfg.get("pricing", {})
            provider = pricing_cfg.get("default_provider", "aws")
            region = pricing_cfg.get("default_region", "us-east-1")
            instance_type = pricing_cfg.get("default_instance_family", "m5.large")
            return self.get_instance(provider, instance_type, region=region)
        return self.get_instance("aws", "m5.large", region="us-east-1")

    def to_dataframe(self) -> pd.DataFrame:
        """Export the full catalog with per-vCPU derived metrics to a DataFrame."""
        rows = []
        for inst in self.list_instances():
            row = inst.model_dump()
            row["on_demand_per_vcpu"] = round(inst.on_demand_per_vcpu, 6)
            row["commit_1yr_per_vcpu"] = round(inst.commit_per_vcpu("1yr"), 6)
            row["commit_3yr_per_vcpu"] = round(inst.commit_per_vcpu("3yr"), 6)
            row["spot_per_vcpu"] = round(inst.spot_per_vcpu, 6)
            row["critical_fractile_1yr"] = round(inst.critical_fractile("1yr"), 4)
            row["critical_fractile_3yr"] = round(inst.critical_fractile("3yr"), 4)
            rows.append(row)
        return pd.DataFrame(rows)

    def __len__(self) -> int:
        return len(self._instances)


class BaseProviderPricingAdapter:
    """Shared base adapter wrapping PricingCatalog for a specific cloud provider."""

    provider: ProviderName
    default_region: str

    def __init__(
        self,
        catalog: Optional[PricingCatalog] = None,
        region: Optional[str] = None,
    ) -> None:
        self.catalog = catalog if catalog is not None else PricingCatalog.load_snapshot()
        self.region = region or self.default_region

    def get_instance(self, instance_type: str, region: Optional[str] = None) -> InstancePricing:
        return self.catalog.get_instance(
            provider=self.provider,
            instance_type=instance_type,
            region=region or self.region,
        )

    def list_instances(
        self,
        family_category: Optional[FamilyCategory] = None,
        region: Optional[str] = None,
    ) -> List[InstancePricing]:
        return self.catalog.list_instances(
            provider=self.provider,
            region=region or self.region,
            family_category=family_category,
        )

    def get_rates_per_vcpu(
        self,
        instance_type: str,
        term: CommitmentTerm = "1yr",
        region: Optional[str] = None,
    ) -> Dict[str, float]:
        return self.get_instance(instance_type, region=region).rates_per_vcpu(term=term)

    def apply_live_updates(
        self,
        updates: Dict[str, Dict[str, float]],
        region: Optional[str] = None,
    ) -> int:
        """
        Safely merge fetched live prices into matching catalog SKUs while enforcing
        pricing invariants. Returns the number of instances updated.
        """
        target_region = region or self.region
        updated_count = 0
        for instance_type, prices in updates.items():
            try:
                current = self.get_instance(instance_type, region=target_region)
            except KeyError:
                continue

            new_od = round(float(prices.get("on_demand_hr", current.on_demand_hr)), 6)
            new_1yr = round(min(float(prices.get("commit_1yr_hr", current.commit_1yr_hr)), new_od), 6)
            new_3yr = round(min(float(prices.get("commit_3yr_hr", current.commit_3yr_hr)), new_1yr, new_od), 6)
            new_spot = round(min(float(prices.get("spot_avg_hr", current.spot_avg_hr)), new_od), 6)
            new_int = float(prices.get("spot_interruption_rate", current.spot_interruption_rate))
            new_int = max(0.0, min(1.0, round(new_int, 4)))

            updated = InstancePricing(
                **{
                    **current.model_dump(),
                    "on_demand_hr": new_od,
                    "commit_1yr_hr": new_1yr,
                    "commit_3yr_hr": new_3yr,
                    "spot_avg_hr": new_spot,
                    "spot_interruption_rate": new_int,
                }
            )
            self.catalog.upsert(updated)
            updated_count += 1
        return updated_count
