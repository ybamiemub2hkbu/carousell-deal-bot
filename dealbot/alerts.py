"""Alert decision logic: pure functions, no I/O, so it is trivial to test.

Sign convention: discount_pct is POSITIVE when the listing is cheaper than fair value
(0.25 = 25% below fair price).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .models import Listing

BLOCKING_FLAGS = {"icloud_or_mdm_locked", "for_parts", "water_damage"}
MIN_PLAUSIBLE_PRICE_HKD = 800.0   # below this a "laptop" is a placeholder/deposit price, not a deal
SUSPICIOUS_DISCOUNT = 0.55        # 55%+ below fair value is more likely a scam/mislabel than a bargain


@dataclass
class Deal:
    listing: Listing
    fair_price: float
    discount_pct: float
    verdict: str                       # "deal" | "suspicious"
    reasons: list[str] = field(default_factory=list)
    features: object = None            # the extracted LaptopFeatures, for the alert text
    fair_low: float | None = None      # typical range of comparable asking prices (model's out-of-fold spread)
    fair_high: float | None = None


def evaluate_deal(listing: Listing, features, fair_price: float | None, *, max_price: float | None,
                  threshold: float, suspicious_cutoff: float = SUSPICIOUS_DISCOUNT,
                  fair_low: float | None = None, fair_high: float | None = None) -> Deal | None:
    """Return a Deal only if the listing is a real laptop, within budget AND clearly underpriced."""
    if features.listing_type != "laptop":
        return None
    if set(features.red_flags) & BLOCKING_FLAGS:
        return None
    price = listing.price_hkd
    if price is None or price < MIN_PLAUSIBLE_PRICE_HKD:
        return None
    if not fair_price or fair_price <= 0:
        return None
    if max_price is not None and price > max_price:
        return None

    discount = (fair_price - price) / fair_price
    if discount < threshold:
        return None

    reasons = [f"{discount:.0%} below model fair price"]
    if max_price is not None:
        reasons.append("within your budget")
    verdict = "suspicious" if discount >= suspicious_cutoff else "deal"
    if verdict == "suspicious":
        reasons.append("unusually cheap: check for scam, damage or a mislabelled item")
    return Deal(listing, fair_price, discount, verdict, reasons, features, fair_low, fair_high)


def blocked(features) -> bool:
    """True for machines nobody should be pointed at (locked, water-damaged, for parts)."""
    return bool(set(features.red_flags) & BLOCKING_FLAGS)
