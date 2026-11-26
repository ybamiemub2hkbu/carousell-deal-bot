"""Data ingestion. `fetch_listings` is the generic seam: swap the source, keep the return type.

Actor: silentflow/carousell-scraper. Input keys (keywords, country, maxItems, sort, priceMin) follow
its published input schema; sort accepts best_match | recent | popular | price_low_to_high |
price_high_to_low. If you switch actors, edit build_actor_input() only.
"""
from __future__ import annotations

import json
import logging
from decimal import Decimal
from pathlib import Path
from typing import Any

from .config import settings
from .costs import apify_run_cap_usd
from .models import Listing, normalize_all

log = logging.getLogger(__name__)

REGIONS = {"hk", "sg", "my", "ph", "tw", "id", "au", "nz", "ca"}
SORTS = ("best_match", "recent", "popular", "price_low_to_high", "price_high_to_low")


class FetchError(RuntimeError):
    """Raised when the scraping layer fails, so callers can skip this watch and carry on."""


def build_actor_input(search_term: str, region: str, max_items: int, *,
                      sort: str = "best_match", price_min: int | None = None,
                      price_max: int | None = None) -> dict[str, Any]:
    if region not in REGIONS:
        raise ValueError(f"unknown region {region!r}; expected one of {sorted(REGIONS)}")
    if sort not in SORTS:
        raise ValueError(f"unknown sort {sort!r}; expected one of {SORTS}")
    actor_input: dict[str, Any] = {
        "keywords": [search_term], "country": region, "maxItems": max_items, "sort": sort,
    }
    if price_min:
        actor_input["priceMin"] = int(price_min)  # a price floor skips most accessories and wasted spend
    if price_max:
        actor_input["priceMax"] = int(price_max)  # listings over budget could never alert, so don't pay for them
    return actor_input


def _dataset_id(run: Any) -> str:
    """apify-client v1 returns a dict, newer versions return a typed object: accept both."""
    dataset_id = getattr(run, "default_dataset_id", None)
    if dataset_id is None and isinstance(run, dict):
        dataset_id = run.get("defaultDatasetId")
    if not dataset_id:
        raise FetchError("Apify run has no default dataset id")
    return str(dataset_id)


def fetch_raw_items(search_term: str, region: str = "hk", max_items: int = 100, *,
                    sort: str = "best_match", price_min: int | None = None,
                    price_max: int | None = None, max_cost_usd: float | None = None,
                    client: Any = None, actor_id: str | None = None) -> list[dict[str, Any]]:
    cap = max_cost_usd if max_cost_usd is not None else apify_run_cap_usd(max_items, settings.apify_max_charge_usd)
    try:
        if client is None:
            if not settings.apify_token:
                raise FetchError("APIFY_TOKEN not found: put it in keys/.env "
                                 "(check with: python -m scripts.check_setup)")
            from apify_client import ApifyClient  # lazy: tests and offline work don't need it

            client = ApifyClient(settings.apify_token)
        run = client.actor(actor_id or settings.apify_actor).call(
            run_input=build_actor_input(search_term, region, max_items, sort=sort, price_min=price_min, price_max=price_max),
            max_total_charge_usd=Decimal(str(cap)),  # Apify stops the run if charges would pass this
        )
        if not run:
            raise FetchError("Apify run returned no result (timeout or failure)")
        return list(client.dataset(_dataset_id(run)).iterate_items())
    except FetchError:
        raise
    except Exception as exc:  # network, auth, quota, actor failure
        raise FetchError(f"Apify fetch failed for {search_term!r}: {exc}") from exc


def fetch_listings(search_term: str, region: str = "hk", max_items: int = 100, **kwargs: Any) -> list[Listing]:
    """Generic seam: any source that returns list[Listing] can replace this function."""
    return normalize_all(fetch_raw_items(search_term, region, max_items, **kwargs))


def save_listings_jsonl(path: str | Path, listings: list[Listing]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for listing in listings:
            f.write(json.dumps(listing.to_dict(), ensure_ascii=False) + "\n")


def load_listings_jsonl(path: str | Path) -> list[Listing]:
    with Path(path).open(encoding="utf-8") as f:
        return [Listing.from_dict(json.loads(line)) for line in f if line.strip()]


def load_listings(paths: list[str | Path]) -> list[Listing]:
    """Several pulls -> one list, each listing once (a later pull overrides an earlier copy)."""
    merged: dict[str, Listing] = {}
    for path in paths:
        for listing in load_listings_jsonl(path):
            merged[listing.listing_id] = listing
    return list(merged.values())
