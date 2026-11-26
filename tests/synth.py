"""Synthetic listings with KNOWN price structure, so tests can check the model recovers it."""
import numpy as np
import pandas as pd

TRUE = {"ram_doubling": 0.30, "storage_doubling": 0.20}


def make_features_csv_frame(n=240, seed=0):
    rng = np.random.default_rng(seed)
    apple = rng.random(n) < 0.6
    ram = rng.choice([8, 16, 32], n, p=[0.5, 0.4, 0.1])
    storage = rng.choice([256, 512, 1024], n, p=[0.45, 0.4, 0.15])
    gen = np.where(apple, rng.integers(1, 6, n), rng.integers(8, 14, n))
    cond = rng.choice(["like_new", "good", "fair"], n, p=[0.5, 0.35, 0.15])
    logp = (7.4 + TRUE["ram_doubling"] * np.log2(ram / 8) + TRUE["storage_doubling"] * np.log2(storage / 256)
            + np.where(apple, 0.35 + 0.12 * (gen - 1), 0.03 * (gen - 8))
            + np.select([cond == "like_new", cond == "good"], [0.08, 0.0], -0.12) + rng.normal(0, 0.09, n))
    df = pd.DataFrame({
        "listing_id": [str(100000 + i) for i in range(n)],
        "title": [f"MacBook Air M{g} {r}GB" if a else f"ThinkPad i5 {r}GB" for a, g, r in zip(apple, gen, ram)],
        "price_hkd": np.exp(logp).round(),
        "carousell_condition": rng.choice(["Like new", "Lightly used"], n, p=[0.8, 0.2]),   # a weak, noisy label
        "extraction_ok": 1, "listing_type": "laptop",
        "brand": np.where(apple, "Apple", "Lenovo"),
        "cpu_family": [f"Apple M{g}" if a else "Intel Core i5" for a, g in zip(apple, gen)],
        "cpu_tier": np.where(apple, "apple_m_base", "intel_i5"),
        "ram_gb": ram, "storage_gb": storage, "screen_inches": np.nan, "release_year": np.nan,
        "gpu_class": "integrated", "import_type": "hk_official",
        "condition_text": cond, "condition_visual": rng.choice(["no_wear", "minor_wear"], n),
        "warranty_months_left": np.nan, "battery_health_pct": np.nan,
    })
    for col in ("acc_charger", "acc_box", "flag_cracked_screen", "flag_icloud_or_mdm_locked", "flag_for_parts", "flag_water_damage"):
        df[col] = 0
    return df
