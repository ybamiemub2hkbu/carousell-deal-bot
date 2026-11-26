"""Laptop feature schema: the ONLY laptop-specific data contract between VLM and price model.

Every validator degrades bad input to None / [] instead of raising, so one sloppy VLM answer
never crashes the pipeline; the price model treats None as "missing".
"""
import re
from typing import Any, ClassVar, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator

LISTING_TYPES = ("laptop", "accessory", "parts_or_broken", "wanted", "bundle", "other")
CPU_TIERS = ("apple_m_base", "apple_m_pro_max", "intel_i3", "intel_i5", "intel_i7", "intel_i9",
             "intel_ultra", "amd_ryzen3", "amd_ryzen5", "amd_ryzen7", "amd_ryzen9", "snapdragon", "other")
GPU_CLASSES = ("integrated", "entry_dgpu", "mid_dgpu", "high_dgpu")
IMPORT_TYPES = ("hk_official", "grey_import", "other")
CONDITION_TEXT = ("new_sealed", "like_new", "good", "fair", "poor")
CONDITION_VISUAL = ("no_wear", "minor_wear", "visible_scratches", "damaged")
ACCESSORIES = ("charger", "box", "receipt", "case_or_sleeve", "mouse")
RED_FLAGS = ("cracked_screen", "dead_pixels", "icloud_or_mdm_locked", "water_damage",
             "keyboard_issue", "battery_service", "for_parts", "no_charger")

_CHOICES = {
    "listing_type": LISTING_TYPES, "cpu_tier": CPU_TIERS, "gpu_class": GPU_CLASSES,
    "import_type": IMPORT_TYPES, "condition_text": CONDITION_TEXT, "condition_visual": CONDITION_VISUAL,
}


def _num(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    match = re.search(r"\d+(?:\.\d+)?", str(value).replace(",", ""))
    return float(match.group()) if match else None


def _int_in_range(value: Any, lo: float, hi: float) -> Optional[int]:
    n = _num(value)
    return int(round(n)) if n is not None and lo <= n <= hi else None


def _vocab_list(value: Any, allowed: tuple) -> list:
    if value is None:
        return []
    if isinstance(value, str):
        value = [value]
    out: list = []
    for item in value:
        s = str(item).strip().lower().replace(" ", "_")
        if s in allowed and s not in out:
            out.append(s)
    return out


class LaptopFeatures(BaseModel):
    model_config = ConfigDict(extra="ignore")

    # What kind of listing is this? Hard-filters accessories / wanted posts / parts machines.
    listing_type: str = "other"
    # Identity
    brand: Optional[str] = None
    model_line: Optional[str] = None
    cpu_family: Optional[str] = None
    cpu_tier: Optional[str] = None
    gpu_class: Optional[str] = None
    # Specs
    ram_gb: Optional[int] = None
    storage_gb: Optional[int] = None
    screen_inches: Optional[float] = None
    release_year: Optional[int] = None
    # Hong Kong market specifics
    import_type: Optional[str] = None            # 港行/行貨 vs 水貨
    warranty_months_left: Optional[int] = None
    battery_health_pct: Optional[int] = None
    # Condition: seller's words vs what the photos show (kept separate on purpose)
    condition_text: Optional[str] = None
    condition_visual: Optional[str] = None
    accessories: list[str] = Field(default_factory=list)
    red_flags: list[str] = Field(default_factory=list)

    CORE_FIELDS: ClassVar[tuple] = ("brand", "cpu_tier", "ram_gb", "storage_gb")

    @field_validator("listing_type", "cpu_tier", "gpu_class", "import_type",
                     "condition_text", "condition_visual", mode="before")
    @classmethod
    def _choice(cls, v: Any, info: ValidationInfo) -> Optional[str]:
        fallback = "other" if info.field_name == "listing_type" else None
        if v is None:
            return fallback
        s = str(v).strip().lower().replace(" ", "_").replace("-", "_")
        return s if s in _CHOICES[info.field_name] else fallback

    @field_validator("brand", "model_line", "cpu_family", mode="before")
    @classmethod
    def _short_text(cls, v: Any) -> Optional[str]:
        if v is None:
            return None
        s = str(v).strip()
        return s[:80] or None

    @field_validator("ram_gb", mode="before")
    @classmethod
    def _ram(cls, v: Any) -> Optional[int]:
        return _int_in_range(v, 2, 256)

    @field_validator("storage_gb", mode="before")
    @classmethod
    def _storage(cls, v: Any) -> Optional[int]:
        n = _num(v)
        if n is None:
            return None
        if isinstance(v, str) and re.search(r"tb", v, re.IGNORECASE):
            n *= 1024
        elif n <= 8:  # a bare "1" or "2" almost certainly means TB
            n *= 1024
        return _int_in_range(n, 64, 8192)

    @field_validator("screen_inches", mode="before")
    @classmethod
    def _screen(cls, v: Any) -> Optional[float]:
        n = _num(v)
        return n if n is not None and 10 <= n <= 20 else None

    @field_validator("release_year", mode="before")
    @classmethod
    def _year(cls, v: Any) -> Optional[int]:
        return _int_in_range(v, 2008, 2027)

    @field_validator("warranty_months_left", mode="before")
    @classmethod
    def _warranty(cls, v: Any) -> Optional[int]:
        return _int_in_range(v, 0, 60)

    @field_validator("battery_health_pct", mode="before")
    @classmethod
    def _battery(cls, v: Any) -> Optional[int]:
        return _int_in_range(v, 1, 100)

    @field_validator("accessories", mode="before")
    @classmethod
    def _acc(cls, v: Any) -> list:
        return _vocab_list(v, ACCESSORIES)

    @field_validator("red_flags", mode="before")
    @classmethod
    def _flags(cls, v: Any) -> list:
        return _vocab_list(v, RED_FLAGS)

    # ---- helpers -------------------------------------------------------------------
    def missing_core(self) -> list:
        return [name for name in self.CORE_FIELDS if getattr(self, name) is None]

    def to_row(self) -> dict:
        """Flat dict for CSV / model training: lists become 0/1 indicator columns."""
        row = self.model_dump(exclude={"accessories", "red_flags"})
        for item in ACCESSORIES:
            row[f"acc_{item}"] = int(item in self.accessories)
        for flag in RED_FLAGS:
            row[f"flag_{flag}"] = int(flag in self.red_flags)
        return row
