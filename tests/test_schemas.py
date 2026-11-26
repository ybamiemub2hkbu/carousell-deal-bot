from dealbot.schemas import LaptopFeatures


def test_coercion_of_messy_vlm_output():
    f = LaptopFeatures.model_validate({
        "listing_type": "Laptop", "ram_gb": "16GB", "storage_gb": "1TB", "screen_inches": '13.6"',
        "release_year": 2022, "cpu_tier": "Apple M2", "battery_health_pct": 150,
        "accessories": ["Charger", "unicorn", "charger"], "red_flags": "cracked screen",
        "brand": "  Apple  ", "unexpected_key": 1,
    })
    assert f.listing_type == "laptop"
    assert (f.ram_gb, f.storage_gb, f.screen_inches, f.release_year) == (16, 1024, 13.6, 2022)
    assert f.cpu_tier is None                 # not in the allowed vocabulary
    assert f.battery_health_pct is None       # out of range
    assert f.accessories == ["charger"]       # unknown dropped, duplicates removed
    assert f.red_flags == ["cracked_screen"]
    assert f.brand == "Apple"


def test_bare_small_storage_number_means_terabytes():
    assert LaptopFeatures(storage_gb=1).storage_gb == 1024
    assert LaptopFeatures(storage_gb=512).storage_gb == 512


def test_nulls_and_garbage_never_raise():
    f = LaptopFeatures.model_validate({"listing_type": None, "ram_gb": None, "storage_gb": "lots",
                                       "accessories": None, "red_flags": None})
    assert f.listing_type == "other" and f.ram_gb is None and f.storage_gb is None
    assert f.accessories == [] and f.red_flags == []


def test_missing_core_and_to_row():
    f = LaptopFeatures(brand="Apple", ram_gb=16, accessories=["charger"], red_flags=["cracked_screen"])
    assert set(f.missing_core()) == {"cpu_tier", "storage_gb"}
    row = f.to_row()
    assert row["acc_charger"] == 1 and row["acc_box"] == 0 and row["flag_cracked_screen"] == 1
    assert "accessories" not in row
