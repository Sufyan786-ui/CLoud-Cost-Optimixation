"""
Script: refresh_prices
Purpose: CLI entry point to fetch latest live cloud pricing across AWS, Azure, and GCP
         and save an updated snapshot to data/pricing/cloud_pricing_snapshot.json.

Usage:
    python -m src.pricing.refresh_prices
    python -m src.pricing.refresh_prices --aws-bulk
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

_PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.pricing.catalog import PricingCatalog
from src.pricing.live_sync import refresh_all_prices

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Refresh live AWS, Azure, and GCP pricing snapshot.")
    parser.add_argument(
        "--aws-bulk",
        action="store_true",
        help="Use official regional AWS EC2 Bulk JSON (~100+ MB) instead of Vantage feed.",
    )
    parser.add_argument(
        "--gcp-api-key",
        type=str,
        default=None,
        help="Optional Google Cloud Billing Catalog API key (defaults to GCP_BILLING_API_KEY env var).",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Fetch and display live pricing without overwriting cloud_pricing_snapshot.json.",
    )
    args = parser.parse_args()

    summary = refresh_all_prices(
        use_aws_bulk_api=args.aws_bulk,
        gcp_api_key=args.gcp_api_key,
        save=not args.no_save,
    )

    catalog = PricingCatalog.load_snapshot()
    df = catalog.to_dataframe()
    cols = [
        "provider",
        "region",
        "instance_type",
        "on_demand_hr",
        "commit_1yr_hr",
        "commit_3yr_hr",
        "spot_avg_hr",
        "spot_interruption_rate",
    ]
    print("\n" + "=" * 88)
    print(f"LIVE PRICING REFRESH SUMMARY: {summary}")
    print("=" * 88)
    print(df[cols].to_string(index=False))
    print("=" * 88 + "\n")


if __name__ == "__main__":
    main()
