from decimal import Decimal
from types import SimpleNamespace

import pytest

from dealbot.costs import apify_run_cap_usd, estimate_cost_usd
from dealbot.fetcher import FetchError, build_actor_input, fetch_listings, fetch_raw_items

ITEMS = [{"id": "111111", "title": "MacBook Air M2", "price": 6500, "images": ["https://img/1.jpg"]},
         {"id": "111111", "title": "duplicate", "price": 1}]


def fake_apify(run_result, items=ITEMS, boom=None):
    calls = []

    class Actor:
        def call(self, run_input, **kwargs):
            calls.append((run_input, kwargs))
            if boom:
                raise boom
            return run_result

    client = SimpleNamespace(actor=lambda actor_id: Actor(),
                             dataset=lambda dataset_id: SimpleNamespace(iterate_items=lambda: iter(items)))
    return client, calls


def test_actor_input_uses_documented_keys():
    assert build_actor_input("MacBook Air", "hk", 20, sort="recent", price_min=2000) == {
        "keywords": ["MacBook Air"], "country": "hk", "maxItems": 20, "sort": "recent", "priceMin": 2000}
    assert "priceMin" not in build_actor_input("x", "hk", 5)


@pytest.mark.parametrize("kwargs", [{"region": "xx"}, {"sort": "cheapest"}])
def test_actor_input_rejects_bad_values(kwargs):
    with pytest.raises(ValueError):
        build_actor_input("x", kwargs.get("region", "hk"), 5, sort=kwargs.get("sort", "best_match"))


@pytest.mark.parametrize("run", [{"defaultDatasetId": "ds1"}, SimpleNamespace(default_dataset_id="ds1")])
def test_accepts_both_dict_and_typed_run_objects(run):
    client, calls = fake_apify(run)
    assert len(fetch_raw_items("x", client=client, max_items=20)) == 2
    assert calls[0][1]["max_total_charge_usd"] == Decimal("0.22")   # spend cap is always sent


def test_fetch_listings_normalises_and_dedupes():
    client, _ = fake_apify({"defaultDatasetId": "ds1"})
    listings = fetch_listings("x", client=client, max_items=20)
    assert [l.listing_id for l in listings] == ["111111"] and listings[0].price_hkd == 6500.0


@pytest.mark.parametrize("client_args", [
    {"run_result": None}, {"run_result": {}}, {"run_result": {"defaultDatasetId": "d"}, "boom": RuntimeError("quota")},
])
def test_failures_become_FetchError(client_args):
    client, _ = fake_apify(**client_args)
    with pytest.raises(FetchError):
        fetch_raw_items("x", client=client)


def test_spend_cap_scales_with_items_but_never_exceeds_ceiling():
    assert apify_run_cap_usd(20, ceiling=2.5) == 0.22
    assert apify_run_cap_usd(100, ceiling=2.5) == 0.91
    assert apify_run_cap_usd(5000, ceiling=2.5) == 2.5


def test_cost_estimate_uses_table_and_refuses_unknown_models():
    assert estimate_cost_usd("Qwen/Qwen3-VL-30B-A3B-Instruct", 1_000_000, 1_000_000) == pytest.approx(0.75)
    assert estimate_cost_usd("some/unknown-model", 1000, 1000) is None
