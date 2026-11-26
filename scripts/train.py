"""Train the fair-price model and print the evidence for it.

    python -m scripts.train data/features_laptop.csv
    python -m scripts.train data/features_laptop.csv --ols          # also write the interpretable coefficient table

Steps: keep only priceable laptops (and show how many each filter removed) -> compare models and feature sets
with repeated 5-fold cross-validation -> pick the simplest configuration within one standard deviation of the
best -> fit on everything and save to models/laptop_price_model.joblib.
"""
import argparse
from pathlib import Path

import pandas as pd

from dealbot import pricing
from dealbot.categories import get_category
from dealbot.config import DATA_DIR

SET_ORDER = list(pricing.FEATURE_SETS)       # simplest first
KIND_ORDER = ["ridge", "gbm"]


def choose(results: list[pricing.CVResult]) -> pricing.CVResult:
    """One-standard-deviation rule: the simplest configuration that is statistically tied with the best."""
    real = [r for r in results if r.kind != "naive"]
    best = min(real, key=lambda r: r.median_ape)
    tied = [r for r in real if r.median_ape <= best.median_ape + best.median_ape_sd]
    return min(tied, key=lambda r: (SET_ORDER.index(r.feature_set), KIND_ORDER.index(r.kind)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", type=Path, nargs="+")
    ap.add_argument("--category", default="laptop")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--model", choices=KIND_ORDER, help="force a model instead of choosing")
    ap.add_argument("--feature-set", choices=SET_ORDER, help="force a feature set instead of choosing")
    ap.add_argument("--ols", action="store_true", help="also write the OLS coefficient table")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    cat = get_category(args.category)
    rows, funnel = pricing.select_training_rows(pricing.load_features_csvs(args.csv))
    print("Training data")
    for label, n in funnel:
        print(f"  {n:>5}  {label}")
    if len(rows) < pricing.MIN_TRAINING_ROWS:
        raise SystemExit(f"\nOnly {len(rows)} usable listings; at least {pricing.MIN_TRAINING_ROWS} are needed "
                         f"(300+ is a good target). Collect and extract more, then run this again.")
    frame, gen_medians = pricing.prepare_frame(rows)
    print(f"  price range HK${frame['price_hkd'].min():,.0f} to HK${frame['price_hkd'].max():,.0f}, "
          f"median HK${frame['price_hkd'].median():,.0f}\n")

    results = pricing.ablation(frame, repeats=args.repeats)
    print("Cross-validation (every listing is predicted by models that never saw it)")
    print(f"  {'model':<6} {'features':<9} {'median error':>13} {'(sd)':>7} {'MAE HK$':>9} {'R2 (log)':>9}")
    for r in results:
        name = "naive" if r.kind == "naive" else r.kind
        feats = "median" if r.kind == "naive" else r.feature_set
        print(f"  {name:<6} {feats:<9} {r.median_ape:>12.1%} {r.median_ape_sd:>7.1%} {r.mae_hkd:>9,.0f} {r.r2_log:>9.2f}")

    by = {(r.kind, r.feature_set): r for r in results}
    best_kind = args.model or choose(results).kind
    print(f"\nWhat each information source adds ({best_kind}, change in median error):")
    for earlier, later in zip(SET_ORDER, SET_ORDER[1:]):
        a, b = by[(best_kind, earlier)], by[(best_kind, later)]
        print(f"  {earlier:>8} -> {later:<8} {a.median_ape:6.1%} -> {b.median_ape:6.1%}  ({b.median_ape - a.median_ape:+.1%})")

    chosen = choose(results)
    kind, feature_set = args.model or chosen.kind, args.feature_set or chosen.feature_set
    print(f"\nSelected: {kind} with feature set {feature_set!r}"
          + ("" if not (args.model or args.feature_set) else "  (forced)"))
    model = pricing.PriceModel.fit(frame, gen_medians, kind, feature_set, repeats=args.repeats,
                                   meta={"funnel": funnel, "files": [str(p) for p in args.csv]})
    out = args.out or cat.model_path
    model.save(out)
    typical = f"{(1 - 2.718281828 ** model.resid_low):.0%} below to {(2.718281828 ** model.resid_high - 1):.0%} above"
    print(f"Saved {out}\n  a typical listing's asking price lands {typical} the model's fair price (middle 80%).")

    pd.DataFrame([{"model": r.kind, "feature_set": r.feature_set, "n": r.n, "median_ape": r.median_ape,
                   "median_ape_sd": r.median_ape_sd, "mae_hkd": r.mae_hkd, "r2_log": r.r2_log} for r in results]
                 ).to_csv(DATA_DIR / "cv_results.csv", index=False)
    print(f"  CV table -> {DATA_DIR / 'cv_results.csv'}")

    if args.ols:
        report = pricing.ols_report(frame)
        report.to_csv(DATA_DIR / "ols_report.csv", index=False)
        print("\nSemi-log OLS (robust standard errors): % change in asking price")
        for _, r in report.iterrows():
            print(f"  {r['term']:<46} {r['pct_effect']:>+8.1%}   [{r['ci95_low']:>+7.1%}, {r['ci95_high']:>+7.1%}]  p={r['p_value']:.3f}")
        print(f"  n={int(report['n_rows'].iloc[0])}, R2={report['r2'].iloc[0]:.2f}  -> {DATA_DIR / 'ols_report.csv'}")


if __name__ == "__main__":
    main()
