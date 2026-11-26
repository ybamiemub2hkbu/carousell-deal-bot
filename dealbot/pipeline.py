"""One watch -> new deals. All collaborators are injected, so the whole flow is testable offline.

Cost order of operations: cheap checks first (price missing, over budget), then the cached features,
and only then a VLM call. Alert history is NOT written here: the caller marks a deal as sent only after
Telegram accepted the message.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable

from pydantic import ValidationError

from .alerts import MIN_PLAUSIBLE_PRICE_HKD, Deal, blocked, evaluate_deal
from .categories import get_category
from .db import Database
from .extractor import Extraction
from .fetcher import FetchError, fetch_listings, load_listings
from .models import Listing
from .pricing import ModelNotTrainedError, load_model, row_for

log = logging.getLogger(__name__)

Fetch = Callable[[dict, int], list[Listing]]


@dataclass
class NearMiss:
    listing: Listing
    fair_price: float
    discount_pct: float


@dataclass
class Scan:
    keyword: str
    fetched: int = 0
    unpriced: int = 0
    over_budget: int = 0
    extraction_failed: int = 0
    not_laptop: int = 0
    priced: int = 0
    already_sent: int = 0
    vlm_calls: int = 0
    deals: list[Deal] = field(default_factory=list)
    closest: NearMiss | None = None
    errors: list[str] = field(default_factory=list)


def make_live_fetch(region: str = "hk", sort: str = "recent") -> Fetch:
    """Newest listings first, with a price floor (placeholder prices) and the watch's budget as a ceiling."""
    def fetch(watch: dict, max_items: int) -> list[Listing]:
        price_max = int(watch["max_price"]) if watch.get("max_price") else None
        return fetch_listings(watch["keyword"], region, max_items, sort=sort,
                              price_min=int(MIN_PLAUSIBLE_PRICE_HKD), price_max=price_max)
    return fetch


def make_replay_fetch(paths: list[str]) -> Fetch:
    """Serve saved listings instead of calling the scraper: free, deterministic, ideal for development and demos."""
    pool = load_listings(paths)

    def fetch(watch: dict, max_items: int) -> list[Listing]:
        tokens = watch["keyword"].lower().split()
        hits = [x for x in pool if all(t in f"{x.title} {x.description}".lower() for t in tokens)]
        return hits[:max_items]
    return fetch


def default_model_for(category: str):
    return load_model(get_category(category).model_path)


def _features_for(listing: Listing, category: str, db: Database, extract: Callable[[Listing], Extraction], scan: Scan):
    schema = get_category(category).feature_schema
    cached = db.get_cached_features(listing)
    if cached:
        try:
            return schema.model_validate_json(cached)
        except ValidationError:
            pass   # schema changed since it was cached: extract again
    result = extract(listing)
    if not result.prefiltered:
        scan.vlm_calls += 1
    db.save_listing(listing, category, result.features.model_dump_json() if result.ok else None)
    return result.features if result.ok else None


def check_watch(watch: dict, *, db: Database, fetch: Fetch, extract: Callable[[Listing], Extraction],
                model_for: Callable[[str], Any] = default_model_for, max_items: int = 30) -> Scan:
    scan = Scan(keyword=watch["keyword"])
    try:
        model = model_for(watch["category"])
    except ModelNotTrainedError as exc:
        scan.errors.append(str(exc))
        return scan
    try:
        listings = fetch(watch, max_items)
    except FetchError as exc:
        log.warning("fetch failed for watch %s: %s", watch["id"], exc)
        scan.errors.append(f"Could not fetch listings right now ({exc})")
        return scan
    scan.fetched = len(listings)

    max_price = watch.get("max_price")
    for listing in listings:
        price = listing.price_hkd
        if price is None or price < MIN_PLAUSIBLE_PRICE_HKD:
            scan.unpriced += 1
            continue
        if max_price is not None and price > max_price:
            scan.over_budget += 1
            continue
        features = _features_for(listing, watch["category"], db, extract, scan)
        if features is None:
            scan.extraction_failed += 1
            continue
        if features.listing_type != "laptop":
            scan.not_laptop += 1
            continue
        fair = model.predict(row_for(listing, features))
        scan.priced += 1
        deal = evaluate_deal(listing, features, fair.fair, max_price=max_price, threshold=watch["threshold"],
                             fair_low=fair.low, fair_high=fair.high)
        if deal is None:
            if not blocked(features):
                discount = (fair.fair - price) / fair.fair
                if scan.closest is None or discount > scan.closest.discount_pct:
                    scan.closest = NearMiss(listing, fair.fair, discount)
            continue
        if db.already_alerted(watch["id"], listing.listing_id, price):
            scan.already_sent += 1
            continue
        scan.deals.append(deal)
    scan.deals.sort(key=lambda d: d.discount_pct, reverse=True)
    return scan
