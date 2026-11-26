"""Deterministic pre-filter for listings that are not a laptop for sale.

In the first real pull, 4 of 20 "MacBook Air" results were buy-back or repair ads (回收 / 收機 / 維修)
carrying meaningless prices (HK$5,555 to HK$34,888). They would distort the price model and fire false
alerts, so they are caught here BEFORE the VLM: free, instant and predictable. The VLM prompt covers the
same ground as a second line of defence.

Patterns are matched against the TITLE only. Descriptions legitimately contain phrases like 只收現金
(cash only) or 收據 (receipt).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_BUYBACK = re.compile(
    r"高價回收|回收|收購|收機|高價收|極高價|現金收|上門收|只收壞|只收爛|求購|\bwtb\b|\bwe buy\b|\bcash for\b",
    re.IGNORECASE)
_REPAIR = re.compile(r"維修|擴容|硬盤容量升級|數據恢復|復原數據|data recovery", re.IGNORECASE)
_DEVICE_FAMILIES = {
    "ipad": re.compile(r"ipad", re.I),
    "iphone": re.compile(r"iphone|手機", re.I),
    "imac": re.compile(r"imac", re.I),
    "mac mini": re.compile(r"mac\s*mini", re.I),
    "mac studio": re.compile(r"mac\s*studio|\bstudio\b", re.I),
    "macbook": re.compile(r"macbook|手提電腦", re.I),
    "watch": re.compile(r"watch", re.I),
}


@dataclass(frozen=True)
class PrefilterHit:
    listing_type: str   # a value of schemas.LISTING_TYPES
    reason: str


def prefilter(title: str) -> PrefilterHit | None:
    """None means "looks like a normal listing, continue to the VLM"."""
    title = title or ""
    if _BUYBACK.search(title):
        return PrefilterHit("wanted", "buy-back / wanted ad")
    if _REPAIR.search(title):
        return PrefilterHit("other", "repair / upgrade service ad")
    if sum(bool(rx.search(title)) for rx in _DEVICE_FAMILIES.values()) >= 3:
        return PrefilterHit("bundle", "title lists three or more device families")
    return None
