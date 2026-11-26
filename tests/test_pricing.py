import numpy as np
import pandas as pd
import pytest

from dealbot import pricing
from dealbot.models import Listing
from dealbot.schemas import LaptopFeatures
from tests.synth import TRUE, make_features_csv_frame


@pytest.fixture(scope="module")
def prepared():
    frame, medians = pricing.prepare_frame(make_features_csv_frame())
    return frame, medians


def test_training_funnel_removes_everything_that_should_not_be_priced():
    df = make_features_csv_frame(100)
    bad = df.iloc[:6].copy()
    bad["listing_id"] = [f"bad{i}" for i in range(6)]
    bad.loc[bad.index[0], "listing_type"] = "wanted"
    bad.loc[bad.index[1], "price_hkd"] = 1
    bad.loc[bad.index[2], "flag_icloud_or_mdm_locked"] = 1
    bad.loc[bad.index[3], "extraction_ok"] = 0
    bad.loc[bad.index[4], ["brand", "cpu_tier", "cpu_family", "ram_gb", "storage_gb"]] = np.nan
    bad.loc[bad.index[5], "listing_type"] = "accessory"
    rows, funnel = pricing.select_training_rows(pd.concat([df, bad], ignore_index=True))
    assert len(rows) == 100
    assert funnel[0] == ("rows loaded", 106) and funnel[-1][1] == 100
    assert not rows["listing_id"].str.startswith("bad").any()


def test_load_features_csvs_dedupes_across_pulls(tmp_path):
    df = make_features_csv_frame(30)
    df.iloc[:20].to_csv(tmp_path / "a.csv", index=False)
    df.iloc[10:].to_csv(tmp_path / "b.csv", index=False)
    assert len(pricing.load_features_csvs([tmp_path / "a.csv", tmp_path / "b.csv"])) == 30


def test_prepare_frame_builds_vendor_specific_generations_and_handles_missing(prepared):
    frame, medians = prepared
    assert set(medians) == {"apple", "intel"} or set(medians) == {"apple"}
    apple = frame[frame["cpu_vendor"] == "apple"]
    assert (apple["apple_gen"] > 0).all() and (apple["intel_gen"] == 0).all()
    blank, _ = pricing.prepare_frame(pd.DataFrame([{"title": "mystery laptop"}]), medians)
    assert blank.loc[0, "cpu_vendor"] == "unknown" and blank.loc[0, "brand"] == "unknown"


def test_model_beats_naive_baseline_by_a_wide_margin(prepared):
    frame, _ = prepared
    naive = pricing.cross_validate(frame, "naive", "specs", repeats=1)
    ridge = pricing.cross_validate(frame, "ridge", "+text", repeats=1)
    gbm = pricing.cross_validate(frame, "gbm", "+text", repeats=1)
    assert ridge.median_ape < 0.10 and gbm.median_ape < 0.15
    assert ridge.median_ape < naive.median_ape / 2.5
    assert ridge.r2_log > 0.8


def test_ablation_shows_a_condition_signal_helps_when_it_truly_drives_price(prepared):
    frame, _ = prepared
    specs = pricing.cross_validate(frame, "ridge", "specs", repeats=1)
    text = pricing.cross_validate(frame, "ridge", "+text", repeats=1)
    assert text.median_ape < specs.median_ape


def test_fit_predict_save_load_roundtrip(prepared, tmp_path):
    frame, medians = prepared
    model = pricing.PriceModel.fit(frame, medians, "ridge", "+photos", repeats=1)
    assert model.resid_low < 0 < model.resid_high and model.meta["n_train"] == len(frame)
    path = tmp_path / "m.joblib"
    model.save(path)
    loaded = pricing.load_model(path)
    truth = make_features_csv_frame().iloc[5].to_dict()
    a, b = model.predict(truth), loaded.predict(truth)
    assert a == b and a.low < a.fair < a.high
    assert abs(a.fair / truth["price_hkd"] - 1) < 0.25


def test_predict_survives_unseen_categories_and_missing_values(prepared):
    frame, medians = prepared
    model = pricing.PriceModel.fit(frame, medians, "gbm", "+photos", repeats=1)
    odd = {"title": "Framework 13", "brand": "Framework", "cpu_tier": "never_seen", "condition_text": "mint",
           "ram_gb": None, "storage_gb": float("nan"), "listing_type": "laptop"}
    result = model.predict(odd)
    assert np.isfinite(result.fair) and result.fair > 0


def test_listing_and_features_become_a_model_row():
    feats = LaptopFeatures(listing_type="laptop", ram_gb=16, cpu_family="Apple M4", accessories=["charger"])
    row = pricing.row_for(Listing("1", "MacBook Air M4", 7000.0, condition_label="Like new"), feats)
    assert row["ram_gb"] == 16 and row["acc_charger"] == 1 and row["carousell_condition"] == "Like new"
    assert row["title"] == "MacBook Air M4"


def test_too_little_data_is_refused_instead_of_producing_a_junk_model():
    frame, medians = pricing.prepare_frame(make_features_csv_frame(20))
    with pytest.raises(pricing.NotEnoughData):
        pricing.PriceModel.fit(frame, medians, "ridge", "specs")


def test_missing_model_file_gives_an_actionable_error(tmp_path):
    with pytest.raises(pricing.ModelNotTrainedError, match="scripts.train"):
        pricing.load_model(tmp_path / "nope.joblib")


def test_ols_report_recovers_the_true_coefficients(prepared):
    frame, _ = prepared
    report = pricing.ols_report(frame).set_index("term")
    ram, storage = report.loc["RAM, per doubling"], report.loc["storage, per doubling"]
    assert abs(ram["coef_log"] - TRUE["ram_doubling"]) < 0.05
    assert abs(storage["coef_log"] - TRUE["storage_doubling"]) < 0.05
    assert ram["ci95_low"] < ram["pct_effect"] < ram["ci95_high"]


def test_release_year_falls_back_to_the_title_when_the_vlm_left_it_blank():
    frame, _ = pricing.prepare_frame(pd.DataFrame([
        {"title": "MacBook Air 13 2020 M1", "release_year": None},
        {"title": "MacBook Air 13 2020 M1", "release_year": 2019},       # an explicit value always wins
        {"title": "MacBook Air", "release_year": None}]))
    assert frame["release_year"].tolist()[:2] == [2020, 2019] and np.isnan(frame["release_year"].iloc[2])
