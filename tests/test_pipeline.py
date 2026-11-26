import json
from types import SimpleNamespace

import pytest

from dealbot.db import Database
from dealbot.extractor import Extraction
from dealbot.fetcher import FetchError
from dealbot.models import Listing
from dealbot.pipeline import check_watch, make_replay_fetch
from dealbot.pricing import FairPrice, ModelNotTrainedError
from dealbot.schemas import LaptopFeatures

WATCH = {"id": 1, "chat_id": 1, "keyword": "macbook air", "category": "laptop", "max_price": 8000.0, "threshold": 0.20}


class FakeModel:
    def predict(self, row):
        return FairPrice(8000.0, 6500.0, 9500.0)


def laptop(**kw):
    return LaptopFeatures(listing_type="laptop", **kw)


class Harness:
    """Counts every call that would cost money."""

    def __init__(self, tmp_path, listings, features=None):
        self.db = Database(tmp_path / "t.sqlite")
        self.db.add_watch(1, "macbook air", 8000.0)          # the alert history references a real watch row
        self.listings, self.features = listings, features or {}
        self.fetch_calls, self.extract_calls = 0, []

    def fetch(self, watch, max_items):
        self.fetch_calls += 1
        if isinstance(self.listings, Exception):
            raise self.listings
        return self.listings

    def extract(self, listing):
        self.extract_calls.append(listing.listing_id)
        feats = self.features.get(listing.listing_id, laptop())
        return Extraction(features=feats, ok=feats is not None) if feats is not None else Extraction(
            features=LaptopFeatures(), ok=False, error="boom")

    def run(self, watch=WATCH, model=FakeModel()):
        return check_watch(watch, db=self.db, fetch=self.fetch, extract=self.extract, model_for=lambda c: model)


LISTINGS = [
    Listing("deal", "MacBook Air M2 8GB", 4800.0, url="https://c/1"),          # 40% below fair: a deal
    Listing("fair", "MacBook Air M2 16GB", 7600.0, url="https://c/2"),         # 5% below: not enough
    Listing("acc", "MacBook Air case", 3000.0),                                 # not a laptop
    Listing("rich", "MacBook Air M4", 9000.0),                                  # over budget: must never reach the VLM
    Listing("free", "MacBook Air free?", None),                                 # no price
    Listing("bad", "MacBook Air weird", 5500.0),                                # extraction fails
    Listing("lock", "MacBook Air locked", 2500.0),                              # iCloud-locked: never a deal, never "closest"
]
FEATURES = {"acc": LaptopFeatures(listing_type="accessory"), "bad": None, "lock": laptop(red_flags=["icloud_or_mdm_locked"])}


def test_one_scan_end_to_end(tmp_path):
    h = Harness(tmp_path, LISTINGS, FEATURES)
    scan = h.run()
    assert [d.listing.listing_id for d in scan.deals] == ["deal"]
    assert round(scan.deals[0].discount_pct, 2) == 0.40
    assert scan.deals[0].fair_low == 6500.0 and scan.deals[0].fair_high == 9500.0
    assert (scan.fetched, scan.priced, scan.not_laptop, scan.over_budget, scan.unpriced, scan.extraction_failed) == (7, 3, 1, 1, 1, 1)
    assert scan.closest.listing.listing_id == "fair" and round(scan.closest.discount_pct, 2) == 0.05
    assert "rich" not in h.extract_calls and "free" not in h.extract_calls    # no VLM spend on listings that can't alert


def test_features_are_cached_so_a_second_scan_costs_nothing(tmp_path):
    h = Harness(tmp_path, LISTINGS[:2])
    h.run()
    first = len(h.extract_calls)
    h.run()
    assert first == 2 and len(h.extract_calls) == 2


def test_failed_extraction_is_not_cached_as_a_success(tmp_path):
    h = Harness(tmp_path, [LISTINGS[5]], FEATURES)
    h.run()
    assert h.db.get_cached_features(LISTINGS[5]) is None
    h.run()
    assert len(h.extract_calls) == 2           # retried, not silently skipped


def test_alert_dedupe_and_price_drop_realert(tmp_path):
    h = Harness(tmp_path, [LISTINGS[0]])
    deal = h.run().deals[0]
    h.db.mark_alerted(1, "deal", deal.listing.price_hkd)
    again = h.run()
    assert again.deals == [] and again.already_sent == 1
    h.listings = [Listing("deal", "MacBook Air M2 8GB", 4000.0, url="https://c/1")]      # price fell 17%
    assert [d.listing.price_hkd for d in h.run().deals] == [4000.0]


def test_fetch_failure_is_reported_not_raised(tmp_path):
    h = Harness(tmp_path, FetchError("apify down"))
    scan = h.run()
    assert scan.deals == [] and "apify down" in scan.errors[0]


def test_untrained_model_stops_before_any_scraping(tmp_path):
    h = Harness(tmp_path, LISTINGS)

    def no_model(category):
        raise ModelNotTrainedError("No trained model. Run: python -m scripts.train")

    scan = check_watch(WATCH, db=h.db, fetch=h.fetch, extract=h.extract, model_for=no_model)
    assert "scripts.train" in scan.errors[0]
    assert h.fetch_calls == 0                   # no credit spent when the answer would be unusable


def test_replay_fetch_matches_keywords_in_title_or_description(tmp_path):
    path = tmp_path / "pull.jsonl"
    rows = [Listing("1", "Apple MacBook Air M2", 5000.0), Listing("2", "ThinkPad X1", 4000.0, description="not a macbook air"),
            Listing("3", "macbook PRO", 9000.0)]
    path.write_text("\n".join(json.dumps(r.to_dict()) for r in rows), encoding="utf-8")
    fetch = make_replay_fetch([str(path)])
    assert [x.listing_id for x in fetch({"keyword": "MacBook Air"}, 10)] == ["1", "2"]
    assert [x.listing_id for x in fetch({"keyword": "macbook air"}, 1)] == ["1"]
