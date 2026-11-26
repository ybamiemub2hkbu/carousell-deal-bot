"""Source-independent listing record + tolerant normaliser for scraper output.

Design notes
- Only fields needed for pricing are kept. Seller names, usernames, GPS coordinates and the
  like are deliberately dropped (data minimisation).
- Apify Store actors use different key names, so lookups try several aliases. After your first
  real run, check the "with price / with images" counts printed by scripts.collect and tighten
  the aliases if something is missing.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Iterable

_NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
_ID_FROM_URL_RE = re.compile(r"(\d{6,})/?(?:[?#].*)?$")


@dataclass
class Listing:
    listing_id: str
    title: str
    price_hkd: float | None
    description: str = ""
    condition_label: str | None = None  # Carousell's own label: "Like new", "Lightly used", ...
    image_urls: list[str] = field(default_factory=list)
    attributes: dict[str, str] = field(default_factory=dict)  # seller-filled item details
    url: str | None = None
    posted_at: str | None = None
    source: str = "carousell_hk"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Listing":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})

    def content_hash(self) -> str:
        """Changes when the seller edits the text/photos, so cached features can be invalidated."""
        attrs = json.dumps(self.attributes, sort_keys=True, ensure_ascii=False)
        payload = "\x1f".join([self.title, self.description, attrs, *self.image_urls[:3]])
        return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def _first(d: dict[str, Any], *keys: str, default: Any = None) -> Any:
    for key in keys:
        value = d.get(key)
        if value not in (None, "", [], {}):
            return value
    return default


def _text(value: Any) -> str | None:
    if isinstance(value, dict):
        value = _first(value, "label", "name", "value")
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def parse_price(value: Any) -> float | None:
    """'HK$6,500' -> 6500.0; 6500 -> 6500.0; garbage / zero / negative -> None."""
    if isinstance(value, dict):
        value = _first(value, "amount", "value", "price")
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) if value > 0 else None
    match = _NUM_RE.search(str(value))
    if not match:
        return None
    try:
        price = float(match.group().replace(",", ""))
    except ValueError:
        return None
    return price if price > 0 else None


def _image_urls(raw: dict[str, Any]) -> list[str]:
    images = _first(raw, "images", "imageUrls", "photos", "photoUrls", "image", "thumbnail", default=[])
    if isinstance(images, (str, dict)):
        images = [images]
    urls: list[str] = []
    for item in images:
        if isinstance(item, str):
            url = item
        elif isinstance(item, dict):
            url = _first(item, "url", "src", "imageUrl", "large", "original")
        else:
            continue
        if isinstance(url, str) and url.startswith("http") and url not in urls:
            urls.append(url)
    return urls


def _attributes(raw: dict[str, Any]) -> dict[str, str]:
    """Seller-filled item details, e.g. {"Storage": "512GB"}. Not personal data, and more reliable than free text."""
    attrs = raw.get("attributes")
    if not isinstance(attrs, dict):
        return {}
    return {str(k).strip(): str(v).strip()[:100] for k, v in attrs.items()
            if str(k).strip() and v not in (None, "")}


def normalize_listing(raw: dict[str, Any]) -> Listing | None:
    """Map one raw scraper item to a Listing, or None if it has no usable id/title."""
    url = _first(raw, "url", "listingUrl", "link", "productUrl")
    listing_id = _first(raw, "listingId", "listing_id", "id", "productId")
    if listing_id is None and isinstance(url, str):
        match = _ID_FROM_URL_RE.search(url)
        listing_id = match.group(1) if match else None
    title = _text(_first(raw, "title", "name"))
    if listing_id is None or not title:
        return None
    return Listing(
        listing_id=str(listing_id),
        title=title,
        price_hkd=parse_price(_first(raw, "price", "priceValue", "askingPrice")),
        description=_text(_first(raw, "description", "desc")) or "",
        condition_label=_text(_first(raw, "condition", "conditionLabel", "itemCondition")),
        image_urls=_image_urls(raw),
        attributes=_attributes(raw),
        url=url if isinstance(url, str) else None,
        posted_at=_text(_first(raw, "postedAt", "createdAt", "timeCreated", "listedAt")),
    )


def normalize_all(raw_items: Iterable[dict[str, Any]]) -> list[Listing]:
    """Normalise and de-duplicate by listing id (search results often repeat items)."""
    seen: dict[str, Listing] = {}
    for raw in raw_items:
        listing = normalize_listing(raw)
        if listing and listing.listing_id not in seen:
            seen[listing.listing_id] = listing
    return list(seen.values())
