"""Collect listings from Carousell HK via Apify and save them as JSONL.

    python -m scripts.collect "MacBook Air" --max-items 20 --dump-raw 2
    python -m scripts.collect "MacBook Air" --max-items 100 --price-min 2000
    python -m scripts.collect "MacBook Air" --max-items 30 --sort recent
"""
import argparse
import json
import re
from datetime import date
from pathlib import Path

from dealbot.config import DATA_DIR, settings
from dealbot.costs import ACTOR_PRICE_PER_1000_USD, apify_run_cap_usd
from dealbot.fetcher import SORTS, fetch_raw_items, save_listings_jsonl
from dealbot.models import normalize_all


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def unique_path(path: Path) -> Path:
    """A pull costs real money: never overwrite an earlier one, add _2, _3... instead."""
    candidate, n = path, 2
    while candidate.exists():
        candidate = path.with_name(f"{path.stem}_{n}{path.suffix}")
        n += 1
    return candidate


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("keyword")
    ap.add_argument("--max-items", type=int, default=100)
    ap.add_argument("--sort", choices=SORTS, default="best_match")
    ap.add_argument("--price-min", type=int, help="HKD floor; skips most accessories/parts and saves money")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--dump-raw", type=int, default=0,
                    help="write the first N RAW items to data/raw_sample.json to inspect the actor's real keys")
    args = ap.parse_args()

    cap = apify_run_cap_usd(args.max_items, settings.apify_max_charge_usd)
    expected = args.max_items * ACTOR_PRICE_PER_1000_USD / 1000
    print(f"Expected cost ~${expected:.2f} (hard cap for this run: ${cap:.2f})")
    if expected * 1.25 + 0.05 > settings.apify_max_charge_usd:
        print(f"  NOTE: the cap is limited by APIFY_MAX_CHARGE_USD={settings.apify_max_charge_usd}; "
              "the run may stop before max-items")

    raw = fetch_raw_items(args.keyword, max_items=args.max_items, sort=args.sort, price_min=args.price_min)
    if args.dump_raw:
        sample = DATA_DIR / "raw_sample.json"
        sample.parent.mkdir(parents=True, exist_ok=True)
        sample.write_text(json.dumps(raw[: args.dump_raw], ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"raw sample -> {sample}  (contains seller data: do not commit or share)")

    listings = normalize_all(raw)
    out = unique_path(args.out or DATA_DIR / f"listings_{slug(args.keyword)}_{args.sort}_{date.today():%Y%m%d}.jsonl")
    save_listings_jsonl(out, listings)

    n = len(listings) or 1
    print(f"{len(raw)} raw items -> {len(listings)} unique listings -> {out}")
    print(f"  with price:       {sum(l.price_hkd is not None for l in listings)}/{len(listings)}")
    print(f"  with images:      {sum(bool(l.image_urls) for l in listings)}/{len(listings)}")
    print(f"  with description: {sum(bool(l.description) for l in listings)}/{len(listings)}")
    print(f"  with condition:   {sum(bool(l.condition_label) for l in listings)}/{len(listings)}")
    print(f"  with attributes:  {sum(bool(l.attributes) for l in listings)}/{len(listings)}"
          "   (seller-filled specs such as RAM/storage; very useful if present)")
    if sum(l.price_hkd is not None for l in listings) < 0.9 * n:
        print("  WARNING: many listings lack a price, so check data/raw_sample.json and the aliases in models.py")


if __name__ == "__main__":
    main()
