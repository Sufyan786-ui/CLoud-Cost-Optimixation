"""
Module: live_sync
Purpose: Orchestrates live multi-cloud pricing refreshes across AWS, Azure, and GCP.
"""

from __future__ import annotations

import logging
from pathlib import Path
import sys
from typing import Dict, Optional

_PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.pricing.aws_pricing import AWSPricingAdapter
from src.pricing.azure_pricing import AzurePricingAdapter
from src.pricing.catalog import DEFAULT_SNAPSHOT_PATH, PricingCatalog
from src.pricing.gcp_pricing import GCPPricingAdapter

logger = logging.getLogger(__name__)


def refresh_all_prices(
    snapshot_path: Optional[Path] = None,
    use_aws_bulk_api: bool = False,
    gcp_api_key: Optional[str] = None,
    save: bool = True,
) -> Dict[str, int]:
    """
    Fetch live pricing for AWS, Azure, and GCP into a PricingCatalog and optionally save.

    Returns a dictionary mapping each provider to the count of updated instances.
    """
    target_path = Path(snapshot_path) if snapshot_path is not None else DEFAULT_SNAPSHOT_PATH
    catalog = PricingCatalog.load_snapshot(target_path)

    aws = AWSPricingAdapter(catalog=catalog)
    azure = AzurePricingAdapter(catalog=catalog)
    gcp = GCPPricingAdapter(catalog=catalog)

    logger.info("Fetching live AWS EC2 + Spot Advisor prices...")
    aws_updates = aws.fetch_live_prices(use_aws_bulk_api=use_aws_bulk_api)

    logger.info("Fetching live Azure VM Retail + Reservation prices...")
    azure_updates = azure.fetch_live_prices(include_reservations=True)

    logger.info("Fetching live GCP Compute Engine prices...")
    gcp_updates = gcp.fetch_live_prices(api_key=gcp_api_key)

    summary = {
        "aws": len(aws_updates),
        "azure": len(azure_updates),
        "gcp": len(gcp_updates),
    }

    if save:
        catalog.save_snapshot(
            target_path,
            extra_metadata={"live_refresh_counts": summary},
        )
        logger.info("Saved updated pricing snapshot to %s", target_path)

    return summary


if __name__ == "__main__":
    from src.pricing.refresh_prices import main

    main()
