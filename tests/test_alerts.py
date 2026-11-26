from dealbot.alerts import evaluate_deal
from dealbot.models import Listing
from dealbot.schemas import LaptopFeatures


def L(price):
    return Listing("1", "t", price)


def F(**kw):
    return LaptopFeatures(listing_type="laptop", **kw)


def test_clear_deal_within_budget():
    deal = evaluate_deal(L(4800), F(), 6500, max_price=6000, threshold=0.2)
    assert deal and deal.verdict == "deal" and round(deal.discount_pct, 2) == 0.26


def test_budget_is_a_hard_AND_not_an_OR():
    assert evaluate_deal(L(6500), F(), 9000, max_price=6000, threshold=0.2) is None


def test_discount_below_threshold_is_ignored():
    assert evaluate_deal(L(6000), F(), 6500, max_price=None, threshold=0.2) is None


def test_extremely_cheap_is_flagged_suspicious_not_a_deal():
    deal = evaluate_deal(L(1500), F(), 6500, max_price=None, threshold=0.2)
    assert deal and deal.verdict == "suspicious"


def test_accessories_and_wanted_posts_never_alert():
    for kind in ("accessory", "wanted", "parts_or_broken", "bundle", "other"):
        feats = LaptopFeatures(listing_type=kind)
        assert evaluate_deal(L(3000), feats, 6500, max_price=None, threshold=0.2) is None


def test_unusable_machines_are_blocked():
    feats = F(red_flags=["icloud_or_mdm_locked"])
    assert evaluate_deal(L(3000), feats, 6500, max_price=None, threshold=0.2) is None


def test_placeholder_and_missing_prices_are_ignored():
    assert evaluate_deal(L(1), F(), 6500, max_price=None, threshold=0.2) is None
    assert evaluate_deal(L(None), F(), 6500, max_price=None, threshold=0.2) is None


def test_missing_or_invalid_fair_price_is_ignored():
    assert evaluate_deal(L(3000), F(), None, max_price=None, threshold=0.2) is None
    assert evaluate_deal(L(3000), F(), 0, max_price=None, threshold=0.2) is None
