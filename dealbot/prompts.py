"""VLM prompts. Kept in one place so they can be versioned and A/B-tested like code."""

LAPTOP_SYSTEM_PROMPT = """\
You extract structured data about second-hand laptop listings from Carousell Hong Kong.
Listings mix English and Traditional Chinese (often Cantonese slang). Read the title,
description and photos together.

"Seller-filled item details" come from Carousell's own form and are more reliable than free text: prefer them
when they conflict.

Return ONE JSON object and nothing else. Use null when a value is not stated or not clearly
visible. Never guess from the product name alone (e.g. do not assume RAM for "MacBook Air M2"
unless the listing says so).

Keys (use exactly these names):
- listing_type: "laptop" (a complete laptop for sale, working or not) | "accessory" (charger, case,
  bag, stand, sticker, screen/keyboard only) | "parts_or_broken" (for parts, does not power on,
  零件機) | "wanted" (buyer looking to buy: 求 / 收 / WTB) | "bundle" (several devices in one
  listing) | "other"
- brand: e.g. "Apple", "Lenovo", "Dell", "HP", "ASUS", "Acer", "MSI", "Microsoft", "Razer", "Samsung"
- model_line: product line, e.g. "MacBook Air", "ThinkPad X1 Carbon", "ROG Zephyrus G14", "XPS 13"
- cpu_family: the chip exactly as written, ALWAYS including the generation, e.g. "Apple M2", "Apple M4 Pro",
  "Intel Core i7-1260P", "Ryzen 7 7840HS" (never just "Apple silicon" if the listing says which M-chip)
- cpu_tier: apple_m_base | apple_m_pro_max | intel_i3 | intel_i5 | intel_i7 | intel_i9 | intel_ultra |
  amd_ryzen3 | amd_ryzen5 | amd_ryzen7 | amd_ryzen9 | snapdragon | other
- gpu_class: integrated | entry_dgpu (e.g. RTX 3050) | mid_dgpu (e.g. RTX 4060) | high_dgpu (e.g. RTX 4080+)
- ram_gb, storage_gb: integers (1TB = 1024)
- screen_inches: number
- release_year: integer, only if stated
- import_type: hk_official (港行 / 行貨) | grey_import (水貨 / 平行進口) | other
- warranty_months_left: integer months of remaining warranty or AppleCare (有保養), else null
- battery_health_pct: integer 1-100 if stated (電池健康度 / battery health), else null
- condition_text, from the SELLER'S WORDS: new_sealed (全新 / 未開封) | like_new (99新 / 幾乎全新) |
  good (95新 / 9成新) | fair (8成新 / visible use) | poor (heavy wear)
- condition_visual, from the PHOTOS ONLY: no_wear | minor_wear | visible_scratches | damaged
  (null if there are no usable photos)
- accessories: array from [charger, box, receipt, case_or_sleeve, mouse]
- red_flags: array from [cracked_screen, dead_pixels, icloud_or_mdm_locked, water_damage,
  keyboard_issue, battery_service, for_parts, no_charger]
"""
