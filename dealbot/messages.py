"""Everything the bot says. Alerts use Telegram HTML, so every piece of listing text is escaped."""
from __future__ import annotations

import html

from .alerts import Deal

HELP_TEXT = """\
Carousell HK laptop deal alerts

/watch "MacBook Air M2" 6000
    alert on listings up to HK$6,000
/watch "ThinkPad X1" 5000 25%
    only when at least 25% below fair price (default 20%)
/list      your watches
/stop 2    remove watch #2
/check     scan now (this spends scraper credit, so it is rate-limited)

Fair price is what a model trained on similar Carousell listings predicts. It is an estimate, not a guarantee: always read the listing, check the photos and ask the seller."""

WATCH_USAGE = 'Usage: /watch "MacBook Air M2" 6000   (optionally add a minimum discount, e.g. 25%)'


def hkd(value: float) -> str:
    return f"HK${value:,.0f}"


def _storage(gb: int) -> str:
    return f"{gb // 1024}TB" if gb >= 1024 and gb % 1024 == 0 else f"{gb}GB"


def _specs(features) -> str:
    if features is None:
        return ""
    bits = []
    if features.cpu_family:
        bits.append(features.cpu_family)
    if features.ram_gb:
        bits.append(f"{features.ram_gb}GB RAM")
    if features.storage_gb:
        bits.append(_storage(features.storage_gb))
    if features.screen_inches:
        bits.append(f'{features.screen_inches:g}"')
    if features.battery_health_pct:
        bits.append(f"battery {features.battery_health_pct}%")
    if features.import_type == "hk_official":
        bits.append("HK official")
    elif features.import_type == "grey_import":
        bits.append("grey import")
    return " · ".join(bits)


def _condition(listing, features) -> str:
    bits = []
    if listing.condition_label:
        bits.append(f"{listing.condition_label} (Carousell)")
    if features is not None and features.condition_visual:
        bits.append(f"photos: {features.condition_visual.replace('_', ' ')}")
    if features is not None and features.red_flags:
        bits.append("flags: " + ", ".join(f.replace("_", " ") for f in features.red_flags))
    return " · ".join(bits)


def format_deal(deal: Deal, watch: dict) -> str:
    def esc(text, quote=False):   # text nodes need < > & escaped; only attributes need quotes escaped
        return html.escape(text, quote=quote)

    listing, features = deal.listing, deal.features
    if deal.verdict == "suspicious":
        head = f"⚠️ <b>Suspiciously cheap: {deal.discount_pct:.0%} below fair price</b>"
    else:
        head = f"🔔 <b>Deal: {deal.discount_pct:.0%} below fair price</b>"
    lines = [head, f"<b>{esc(listing.title[:120])}</b>"]
    price_line = f"Asking {hkd(listing.price_hkd)} · fair ≈ {hkd(deal.fair_price)}"
    if deal.fair_low and deal.fair_high:
        price_line += f" (typically {hkd(deal.fair_low)} to {hkd(deal.fair_high)})"
    lines.append(price_line)
    for extra in (_specs(features), _condition(listing, features)):
        if extra:
            lines.append(esc(extra))
    if deal.verdict == "suspicious":
        lines.append("Prices this far below the norm are more often scams, damage or mislabelled items than bargains.")
    if listing.url:
        lines.append(f'<a href="{esc(listing.url, quote=True)}">Open on Carousell</a>')
    lines.append(esc(f'Watch #{watch["id"]}: "{watch["keyword"]}"' + (f" up to {hkd(watch['max_price'])}" if watch.get("max_price") else "")))
    return "\n".join(lines)


def format_watch(watch: dict) -> str:
    budget = f" up to {hkd(watch['max_price'])}" if watch.get("max_price") else ""
    return f'#{watch["id"]}  "{watch["keyword"]}"{budget}, alert at {watch["threshold"]:.0%}+ below fair'


def format_scan_summary(scan, watch: dict) -> str:
    head = f'"{watch["keyword"]}"'
    if scan.errors:
        return f"{head}: ⚠️ {scan.errors[0]}"
    parts = [f"scanned {scan.fetched} listings", f"{scan.priced} priced as real laptops"]
    if scan.deals:
        parts.append(f"{len(scan.deals)} new deal(s)")
    else:
        parts.append(f"no new deals at {watch['threshold']:.0%}+ below fair")
    text = f"{head}: " + ", ".join(parts) + "."
    if not scan.deals and scan.closest:
        c = scan.closest
        text += f" Closest: {c.discount_pct:+.0%} vs fair, {hkd(c.listing.price_hkd)} for \"{c.listing.title[:50]}\"."
    return text
