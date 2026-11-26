from dataclasses import asdict

import pytest

from dealbot.models import normalize_all, normalize_listing, parse_price


@pytest.mark.parametrize("raw,expected", [
    ("HK$6,500", 6500.0), (6500, 6500.0), ("6500.50", 6500.5), ({"amount": 4200}, 4200.0),
    (0, None), (-5, None), ("free", None), (None, None), (True, None),
])
def test_parse_price(raw, expected):
    assert parse_price(raw) == expected


def test_normalize_handles_mixed_image_shapes_and_aliases():
    listing = normalize_listing({
        "listingId": 123456789, "title": " MacBook Air M2 ", "price": "HK$6,500",
        "condition": {"label": "Like new"}, "description": "16GB 512GB",
        "images": [{"url": "https://img/1.jpg"}, "https://img/2.jpg", "https://img/2.jpg", "not-a-url"],
        "url": "https://www.carousell.com.hk/p/macbook-123456789/",
    })
    assert listing.listing_id == "123456789"
    assert listing.title == "MacBook Air M2"
    assert listing.price_hkd == 6500.0
    assert listing.condition_label == "Like new"
    assert listing.image_urls == ["https://img/1.jpg", "https://img/2.jpg"]


def test_id_falls_back_to_url():
    listing = normalize_listing({"title": "x", "url": "https://www.carousell.com.hk/p/x-987654321/"})
    assert listing.listing_id == "987654321"


def test_unusable_items_are_dropped():
    assert normalize_listing({"title": "no id"}) is None
    assert normalize_listing({"id": 1}) is None


def test_dedupe_by_listing_id():
    rows = [{"id": 1, "title": "a"}, {"id": 1, "title": "a again"}, {"id": 2, "title": "b"}]
    assert [l.listing_id for l in normalize_all(rows)] == ["1", "2"]


def test_no_seller_data_survives_normalisation():
    listing = normalize_listing({"id": 1, "title": "t", "sellerUsername": "bob", "latitude": 22.3})
    assert not any("seller" in k or "lat" in k or "lon" in k for k in asdict(listing))


def test_content_hash_changes_when_text_changes():
    a = normalize_listing({"id": 1, "title": "t", "description": "one"})
    b = normalize_listing({"id": 1, "title": "t", "description": "two"})
    assert a.content_hash() != b.content_hash()


def test_seller_filled_attributes_are_kept_and_affect_the_hash():
    raw = {"id": 1, "title": "t", "attributes": {"Storage": "512GB", " ": "x", "RAM": None, "Model": "Air"}}
    listing = normalize_listing(raw)
    assert listing.attributes == {"Storage": "512GB", "Model": "Air"}
    other = normalize_listing({**raw, "attributes": {"Storage": "256GB"}})
    assert listing.content_hash() != other.content_hash()
    assert normalize_listing({"id": 2, "title": "t", "attributes": "oops"}).attributes == {}
