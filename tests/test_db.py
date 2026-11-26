import pytest

from dealbot.db import Database
from dealbot.models import Listing


@pytest.fixture
def db(tmp_path):
    return Database(tmp_path / "t.sqlite")


def test_watch_crud_and_ownership(db):
    wid = db.add_watch(chat_id=1, keyword="MacBook Air M2", max_price=6000)
    db.add_watch(chat_id=2, keyword="ThinkPad")
    assert [w["keyword"] for w in db.list_watches(chat_id=1)] == ["MacBook Air M2"]
    assert len(db.list_watches()) == 2
    assert db.remove_watch(chat_id=2, watch_id=wid) is False   # not the owner
    assert db.remove_watch(chat_id=1, watch_id=wid) is True
    assert db.list_watches(chat_id=1) == []


def test_feature_cache_invalidates_when_listing_is_edited(db):
    listing = Listing("1", "MacBook", 6000.0, description="v1")
    assert db.get_cached_features(listing) is None
    db.save_listing(listing, "laptop", '{"ram_gb": 16}')
    assert db.get_cached_features(listing) == '{"ram_gb": 16}'
    edited = Listing("1", "MacBook", 6000.0, description="v2: now with charger")
    assert db.get_cached_features(edited) is None


def test_alert_dedupe_is_per_watch_and_realerts_on_price_drop(db):
    w1 = db.add_watch(1, "a")
    w2 = db.add_watch(2, "a")
    db.mark_alerted(w1, "L1", 5000.0)
    assert db.already_alerted(w1, "L1", 5000.0) is True
    assert db.already_alerted(w1, "L1", 4900.0) is True     # tiny drop: stay quiet
    assert db.already_alerted(w1, "L1", 4500.0) is False    # >=5% drop: alert again
    assert db.already_alerted(w2, "L1", 5000.0) is False    # a different watch still gets its alert


def test_deleting_a_watch_removes_its_alert_history(db):
    wid = db.add_watch(1, "a")
    db.mark_alerted(wid, "L1", 5000.0)
    db.remove_watch(1, wid)
    with db._conn() as conn:
        assert conn.execute("SELECT COUNT(*) FROM alerts_sent").fetchone()[0] == 0
