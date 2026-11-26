from dealbot.alerts import Deal
from dealbot.messages import format_deal, format_scan_summary, format_watch
from dealbot.models import Listing
from dealbot.pipeline import NearMiss, Scan
from dealbot.schemas import LaptopFeatures

WATCH = {"id": 3, "keyword": "MacBook Air M2", "max_price": 6000.0, "threshold": 0.2}


def deal(verdict="deal", title="MacBook Air M2 <b>13</b>"):
    listing = Listing("1", title, 4800.0, condition_label="Like new", url='https://www.carousell.com.hk/p/1/?a="x"')
    feats = LaptopFeatures(listing_type="laptop", cpu_family="Apple M2", ram_gb=16, storage_gb=1024,
                           battery_health_pct=93, import_type="hk_official", condition_visual="minor_wear")
    return Deal(listing, 7000.0, 0.314, verdict, [], feats, 5900.0, 8200.0)


def test_deal_message_has_the_facts_a_buyer_needs():
    text = format_deal(deal(), WATCH)
    for expected in ("31% below fair price", "HK$4,800", "HK$7,000", "HK$5,900 to HK$8,200", "Apple M2", "16GB RAM",
                     "1TB", "battery 93%", "HK official", "Like new (Carousell)", "photos: minor wear",
                     'Watch #3: "MacBook Air M2" up to HK$6,000'):
        assert expected in text


def test_listing_text_cannot_inject_markup():
    text = format_deal(deal(title='<script>alert(1)</script> & "quotes"'), WATCH)
    assert "<script>" not in text and "&lt;script&gt;" in text
    assert 'href="https://www.carousell.com.hk/p/1/?a=&quot;x&quot;"' in text


def test_suspicious_deals_are_labelled_as_a_warning():
    text = format_deal(deal("suspicious"), WATCH)
    assert text.startswith("⚠️") and "scams" in text


def test_message_survives_missing_features_and_band():
    d = deal()
    d.features, d.fair_low, d.fair_high = None, None, None
    assert "HK$4,800" in format_deal(d, WATCH)


def test_watch_and_summary_lines():
    assert format_watch({"id": 2, "keyword": "x", "max_price": 5000.0, "threshold": 0.25}) == '#2  "x" up to HK$5,000, alert at 25%+ below fair'
    scan = Scan(keyword="x", fetched=30, priced=17, closest=NearMiss(Listing("1", "MacBook Air", 6200.0), 6800.0, 0.088))
    summary = format_scan_summary(scan, WATCH)
    assert "scanned 30" in summary and "no new deals" in summary and "+9% vs fair" in summary
    assert "⚠️" in format_scan_summary(Scan(keyword="x", errors=["model missing"]), WATCH)
