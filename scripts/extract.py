"""Run the VLM over one or more JSONL pulls and write a features CSV (the price-model training set).

    python -m scripts.extract data/listings_macbook-air_20261125.jsonl --limit 20
    python -m scripts.extract data/listings_*.jsonl --workers 4

Safe to re-run after every new pull: listings already extracted successfully are skipped, so you only
pay for new ones. Titles that are obviously buy-back or repair ads are settled without calling the VLM.
"""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dealbot.categories import get_category
from dealbot.config import DATA_DIR, settings
from dealbot.costs import estimate_cost_usd
from dealbot.extractor import extract_features, make_client
from dealbot.fetcher import load_listings

LISTING_COLUMNS = ("listing_id", "title", "price_hkd", "condition_label", "url")
RUN_COLUMNS = ("extraction_ok", "used_images", "image_mode", "prefiltered", "prompt_tokens", "completion_tokens")


def read_done(path: Path) -> dict[str, dict]:
    """Rows from an earlier run that extracted successfully, keyed by listing id."""
    if not path.is_file():
        return {}
    with path.open(newline="", encoding="utf-8") as f:
        return {row["listing_id"]: row for row in csv.DictReader(f) if row.get("extraction_ok") == "1"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=Path, nargs="+")
    ap.add_argument("--category", default="laptop")
    ap.add_argument("--model", default=settings.vlm_model)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--limit", type=int, default=0, help="only process the first N listings")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true", help="re-extract everything, ignoring the existing CSV")
    args = ap.parse_args()

    cat = get_category(args.category)
    listings = load_listings(args.input)
    if args.limit:
        listings = listings[: args.limit]
    out = args.out or DATA_DIR / f"features_{args.category}.csv"
    done = {} if args.force else read_done(out)
    todo = [x for x in listings if x.listing_id not in done]
    print(f"{len(listings)} listings: {len(listings) - len(todo)} already extracted, {len(todo)} to do")

    columns = [*LISTING_COLUMNS, *RUN_COLUMNS, *cat.feature_schema().to_row().keys()]
    client = make_client() if todo else None

    def work(listing):
        ex = extract_features(listing, category=args.category, client=client, model=args.model)
        base = {k: getattr(listing, k) for k in LISTING_COLUMNS}
        return {**base, "extraction_ok": int(ex.ok), "used_images": int(ex.used_images), "image_mode": ex.image_mode or "",
                "prefiltered": ex.prefiltered or "", "prompt_tokens": ex.prompt_tokens,
                "completion_tokens": ex.completion_tokens, **ex.features.to_row()}

    new_rows, ok, tokens_in, tokens_out = [], 0, 0, 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, row in enumerate(pool.map(work, todo), 1):
            new_rows.append(row)
            ok += row["extraction_ok"]
            tokens_in += row["prompt_tokens"]
            tokens_out += row["completion_tokens"]
            if i % 10 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} done ({ok} extracted ok)")

    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, restval="", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(done.values())
        writer.writerows(new_rows)

    skipped = sum(1 for r in new_rows if r["prefiltered"])
    failed = sum(1 for r in new_rows if not r["extraction_ok"])
    fallback = sum(1 for r in new_rows if r["image_mode"] == "data")
    cost = estimate_cost_usd(args.model, tokens_in, tokens_out)
    cost_text = f"~${cost:.4f}" if cost is not None else "unknown (model not in dealbot/costs.py)"
    print(f"features -> {out}  ({len(done) + sum(r['extraction_ok'] for r in new_rows)} usable rows)")
    print(f"  settled by title filter (no VLM call): {skipped} | photos sent as local copies: {fallback} | failed: {failed}")
    print(f"  {args.model}: {tokens_in:,} in + {tokens_out:,} out tokens, cost {cost_text}")


if __name__ == "__main__":
    main()
