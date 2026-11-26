"""SQLite storage: watches, cached listings/features, and per-watch alert history.

SQLite instead of watches.json because the bot handlers and the scheduled job both write,
and a JSON file has no protection against concurrent writes. A connection is opened per call,
which is cheap for SQLite and safe with asyncio.to_thread.
"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from .models import Listing

REALERT_FACTOR = 0.95  # re-alert on the same listing only if the price fell by >= 5%

SCHEMA = """
CREATE TABLE IF NOT EXISTS watches (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    chat_id    INTEGER NOT NULL,
    keyword    TEXT    NOT NULL,
    category   TEXT    NOT NULL DEFAULT 'laptop',
    max_price  REAL,
    threshold  REAL    NOT NULL DEFAULT 0.20,
    created_at TEXT    NOT NULL
);
CREATE TABLE IF NOT EXISTS listings (
    listing_id    TEXT PRIMARY KEY,
    category      TEXT NOT NULL,
    title         TEXT,
    price_hkd     REAL,
    url           TEXT,
    content_hash  TEXT,
    features_json TEXT,
    first_seen    TEXT NOT NULL,
    last_seen     TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS usage (
    day   TEXT PRIMARY KEY,
    items INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS alerts_sent (
    watch_id   INTEGER NOT NULL REFERENCES watches(id) ON DELETE CASCADE,
    listing_id TEXT    NOT NULL,
    price_hkd  REAL,
    sent_at    TEXT    NOT NULL,
    PRIMARY KEY (watch_id, listing_id)
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Database:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as conn:
            conn.executescript(SCHEMA)

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    # ---- watches -------------------------------------------------------------------
    def add_watch(self, chat_id: int, keyword: str, max_price: float | None = None,
                  category: str = "laptop", threshold: float = 0.20) -> int:
        with self._conn() as conn:
            cur = conn.execute(
                "INSERT INTO watches (chat_id, keyword, category, max_price, threshold, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (chat_id, keyword, category, max_price, threshold, _now()),
            )
            return int(cur.lastrowid)

    def list_watches(self, chat_id: int | None = None) -> list[dict[str, Any]]:
        sql, args = "SELECT * FROM watches", ()
        if chat_id is not None:
            sql, args = sql + " WHERE chat_id = ?", (chat_id,)
        with self._conn() as conn:
            return [dict(r) for r in conn.execute(sql + " ORDER BY id", args)]

    def remove_watch(self, chat_id: int, watch_id: int) -> bool:
        """Only the owner can delete a watch."""
        with self._conn() as conn:
            cur = conn.execute("DELETE FROM watches WHERE id = ? AND chat_id = ?", (watch_id, chat_id))
            return cur.rowcount > 0

    # ---- listings / feature cache --------------------------------------------------
    def get_cached_features(self, listing: Listing) -> str | None:
        """Cached VLM output, but only if the listing text/photos haven't changed since."""
        with self._conn() as conn:
            row = conn.execute(
                "SELECT content_hash, features_json FROM listings WHERE listing_id = ?",
                (listing.listing_id,),
            ).fetchone()
        if row and row["content_hash"] == listing.content_hash():
            return row["features_json"]
        return None

    def save_listing(self, listing: Listing, category: str, features_json: str | None) -> None:
        now = _now()
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO listings (listing_id, category, title, price_hkd, url, content_hash, "
                "features_json, first_seen, last_seen) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(listing_id) DO UPDATE SET title = excluded.title, "
                "price_hkd = excluded.price_hkd, url = excluded.url, "
                "content_hash = excluded.content_hash, features_json = excluded.features_json, "
                "last_seen = excluded.last_seen",
                (listing.listing_id, category, listing.title, listing.price_hkd, listing.url,
                 listing.content_hash(), features_json, now, now),
            )

    # ---- alert history (per watch, not global) ---------------------------------------
    def already_alerted(self, watch_id: int, listing_id: str, price: float | None) -> bool:
        with self._conn() as conn:
            row = conn.execute(
                "SELECT price_hkd FROM alerts_sent WHERE watch_id = ? AND listing_id = ?",
                (watch_id, listing_id),
            ).fetchone()
        if row is None:
            return False
        sent = row["price_hkd"]
        if sent is None or price is None:
            return True
        return price >= sent * REALERT_FACTOR

    def mark_alerted(self, watch_id: int, listing_id: str, price: float | None) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT INTO alerts_sent (watch_id, listing_id, price_hkd, sent_at) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(watch_id, listing_id) DO UPDATE SET price_hkd = excluded.price_hkd, "
                "sent_at = excluded.sent_at",
                (watch_id, listing_id, price, _now()),
            )

    # ---- spend guard: listings bought from the scraper per UTC day ---------------------------------
    def items_used_today(self) -> int:
        with self._conn() as conn:
            row = conn.execute("SELECT items FROM usage WHERE day = ?", (_now()[:10],)).fetchone()
        return int(row["items"]) if row else 0

    def add_items_used(self, n: int) -> None:
        with self._conn() as conn:
            conn.execute("INSERT INTO usage (day, items) VALUES (?, ?) "
                         "ON CONFLICT(day) DO UPDATE SET items = items + excluded.items", (_now()[:10], int(n)))
