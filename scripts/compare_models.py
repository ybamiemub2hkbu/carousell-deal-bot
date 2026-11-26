"""Run the SAME listings through several VLMs and compare quality + real cost before committing.

    python -m scripts.compare_models data/listings_macbook-air_20261119.jsonl --limit 20 \\
        --models Qwen/Qwen3-VL-30B-A3B-Instruct inclusionAI/Ling-3.0-flash-VL

Outputs a summary and data/model_comparison.csv. Open the CSV and check the rows in the
`disagree` column by hand against the listing: that is how you learn which model is right.
"""
import argparse
import csv
import itertools
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dealbot.config import DATA_DIR
from dealbot.costs import estimate_cost_usd
from dealbot.extractor import extract_features, make_client
from dealbot.fetcher import load_listings

COMPARE_FIELDS = ("listing_type", "brand", "cpu_tier", "ram_gb", "storage_gb",
                  "condition_text", "condition_visual", "import_type")
DEFAULT_MODELS = ("Qwen/Qwen3-VL-30B-A3B-Instruct", "inclusionAI/Ling-3.0-flash-VL")


def disagreements(row_a: dict, row_b: dict, fields=COMPARE_FIELDS) -> list[str]:
    """Fields where BOTH models gave a value and the values differ."""
    return [f for f in fields
            if row_a.get(f) is not None and row_b.get(f) is not None and row_a[f] != row_b[f]]


def field_agreement(rows_a: list[dict], rows_b: list[dict], fields=COMPARE_FIELDS) -> dict[str, tuple[int, int]]:
    """Per field: (agreements, comparable), counting only listings where both models gave a value."""
    result = {}
    for f in fields:
        pairs = [(a[f], b[f]) for a, b in zip(rows_a, rows_b) if a.get(f) is not None and b.get(f) is not None]
        result[f] = (sum(x == y for x, y in pairs), len(pairs))
    return result


def null_rate(rows: list[dict], field: str) -> float:
    return sum(r.get(field) is None for r in rows) / len(rows) if rows else 0.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=Path, nargs="+")
    ap.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=DATA_DIR / "model_comparison.csv")
    args = ap.parse_args()

    listings = load_listings(args.input)[: args.limit]
    if not listings:
        raise SystemExit("no listings to process")
    client = make_client()
    n = len(listings)

    results = {}
    for model in args.models:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            results[model] = list(pool.map(lambda l, m=model: extract_features(l, client=client, model=m), listings))

    rows = {m: [e.features.to_row() for e in exts] for m, exts in results.items()}

    for model, exts in results.items():
        tin, tout = sum(e.prompt_tokens for e in exts), sum(e.completion_tokens for e in exts)
        cost = estimate_cost_usd(model, tin, tout)
        print(f"\n{model}")
        print(f"  extraction ok: {sum(e.ok for e in exts)}/{n}   used photos: {sum(e.used_images for e in exts)}/{n}")
        print(f"  tokens per listing: {tin // n:,} in + {tout // n:,} out")
        if cost is None:
            print("  cost: model not in dealbot/costs.py, so add its price to see a number")
        else:
            print(f"  cost: ${cost:.4f} for {n} listings, ~${cost / n * 1000:.2f} per 1,000")
        print("  missing values: " + ", ".join(f"{f} {null_rate(rows[model], f):.0%}" for f in COMPARE_FIELDS))

    for a, b in itertools.combinations(args.models, 2):
        print(f"\nAgreement {a} vs {b} (only where both gave a value):")
        for f, (agree, total) in field_agreement(rows[a], rows[b]).items():
            print(f"  {f:<18} {agree}/{total}")

    with args.out.open("w", newline="", encoding="utf-8") as fh:
        columns = ["listing_id", "title", "price_hkd"] + [f"{f}__{i}" for f in COMPARE_FIELDS
                                                          for i, _ in enumerate(args.models)] + ["disagree"]
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        for idx, listing in enumerate(listings):
            row = {"listing_id": listing.listing_id, "title": listing.title, "price_hkd": listing.price_hkd}
            for i, model in enumerate(args.models):
                for f in COMPARE_FIELDS:
                    row[f"{f}__{i}"] = rows[model][idx].get(f)
            diff = set()
            for a, b in itertools.combinations(args.models, 2):
                diff |= set(disagreements(rows[a][idx], rows[b][idx]))
            row["disagree"] = ",".join(sorted(diff))
            writer.writerow(row)
    print(f"\nside-by-side -> {args.out}  (column suffix: " +
          ", ".join(f"__{i}={m}" for i, m in enumerate(args.models)) + ")")


if __name__ == "__main__":
    main()
