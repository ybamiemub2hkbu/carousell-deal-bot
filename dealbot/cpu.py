"""CPU vendor and generation, parsed deterministically from text.

Why: the VLM's `cpu_tier` lumps every Apple chip into `apple_m_base`, but in the first real pull a
MacBook Air cost about HK$3,000 with an M1, HK$5,500 with an M2, HK$7,800 with an M4 and HK$9,000
with an M5. Chip generation is the strongest single price driver, so it gets its own feature.
Generation numbers are only comparable WITHIN a vendor (Apple M1..M5, Intel 8th..14th gen, Ryzen
3000..9000), which is why the price model uses one column per vendor.
"""
from __future__ import annotations

import re

_APPLE = re.compile(r"(?<![A-Za-z0-9])M([1-9])(?![0-9])")
_INTEL_MODEL = re.compile(r"\bi[3579][\s-]*(\d{4,5})", re.IGNORECASE)
_INTEL_ORDINAL = re.compile(r"(\d{1,2})\s*(?:st|nd|rd|th)[\s-]*gen", re.IGNORECASE)
_RYZEN = re.compile(r"ryzen[\s-]*[3579][\s-]*(?:pro[\s-]*)?(\d)\d{3}", re.IGNORECASE)


def _intel_gen_from_model(digits: str) -> int | None:
    number = int(digits)
    if 2000 <= number <= 2029:          # "i5 2019" is a year, not a model number
        return None
    if len(digits) == 5:                # 12700H -> 12
        gen = int(digits[:2])
    else:                               # 8250U -> 8, but 1135G7 -> 11
        two = int(digits[:2])
        gen = two if 10 <= two <= 15 else int(digits[0])
    return gen if 4 <= gen <= 15 else None


def parse_vendor_gen(text: str) -> tuple[str | None, int | None]:
    """Best guess at (vendor, generation) from one piece of text."""
    if m := _APPLE.search(text):
        return "apple", int(m.group(1))
    if m := _RYZEN.search(text):
        return "amd", int(m.group(1))
    if m := _INTEL_MODEL.search(text):
        return "intel", _intel_gen_from_model(m.group(1))
    if m := _INTEL_ORDINAL.search(text):
        gen = int(m.group(1))
        return "intel", gen if 4 <= gen <= 15 else None
    lowered = text.lower()
    if "ryzen" in lowered:
        return "amd", None
    if "apple silicon" in lowered:
        return "apple", None
    if "intel" in lowered or re.search(r"\bi[3579]\b", lowered):
        return "intel", None
    return None, None


_YEAR = re.compile(r"(?<![0-9])(20(?:1[5-9]|2[0-7]))(?![0-9])")


def year_from_text(text: str | None) -> int | None:
    """A release year written in the title ("MacBook Air 13 2020 M1"). Intel-era listings often give a year but no chip."""
    match = _YEAR.search(text or "")
    return int(match.group(1)) if match else None


def derive_cpu(cpu_family: str | None, cpu_tier: str | None, *fallback_texts: str | None) -> tuple[str | None, int | None]:
    """VLM-reported chip first, then the listing title, then the description."""
    vendor_from_tier = None
    if cpu_tier:
        for prefix, name in (("apple", "apple"), ("intel", "intel"), ("amd", "amd")):
            if cpu_tier.startswith(prefix):
                vendor_from_tier = name
    vendor, gen = None, None
    for text in (cpu_family, *fallback_texts):
        if not text:
            continue
        v, g = parse_vendor_gen(str(text))
        vendor = vendor or v
        if g is not None and (v is None or v == (vendor_from_tier or vendor)):
            return v or vendor_from_tier, g
    return vendor_from_tier or vendor, None
