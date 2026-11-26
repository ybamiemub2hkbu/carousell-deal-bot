"""Hedonic price model: what should a listing like this cost?

Target is log(asking price in HKD). Two estimators are compared with repeated k-fold cross-validation
(a single hold-out split is far too noisy at a few hundred listings):

  ridge  regularised linear model on log price: the hedonic-regression baseline, interpretable
  gbm    gradient boosting with ABSOLUTE-ERROR loss: a median regression, so a few absurd listings
         (scams, typos, "make an offer" prices) do not drag the fair price around

Features come in nested groups so we can measure what each source of information adds:
  specs     RAM, storage, chip vendor + generation, brand, screen, year, GPU
  +label    Carousell's own condition label
  +text     what the seller wrote: condition, battery health, warranty, import type, accessories, flags
  +photos   what the VLM saw in the photos

"Fair price" is the model's median asking price for comparable listings. The typical range
(fair_low .. fair_high) comes from the spread of out-of-fold residuals, so it is an honest measure of
how well the model predicts listings it has NOT seen.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, NamedTuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .alerts import MIN_PLAUSIBLE_PRICE_HKD
from .cpu import derive_cpu, year_from_text
from .schemas import ACCESSORIES, RED_FLAGS

MIN_TRAINING_ROWS = 60
VENDORS = ("apple", "intel", "amd")
NUMERIC_RAW = ("ram_gb", "storage_gb", "screen_inches", "release_year", "warranty_months_left", "battery_health_pct")
TEXT_RAW = ("brand", "cpu_family", "cpu_tier", "gpu_class", "import_type", "condition_text", "condition_visual",
            "carousell_condition", "title")


class NotEnoughData(ValueError):
    pass


class ModelNotTrainedError(RuntimeError):
    pass


class FairPrice(NamedTuple):
    fair: float
    low: float
    high: float


# --------------------------------------------------------------------------------------------------
# feature groups
# --------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class FeatureSet:
    numeric: tuple[str, ...]
    categorical: tuple[str, ...]
    flags: tuple[str, ...] = ()

    def plus(self, numeric=(), categorical=(), flags=()) -> "FeatureSet":
        return FeatureSet(self.numeric + tuple(numeric), self.categorical + tuple(categorical), self.flags + tuple(flags))

    @property
    def columns(self) -> list[str]:
        return [*self.numeric, *self.categorical, *self.flags]


_SPECS = FeatureSet(
    numeric=("log2_ram", "log2_storage", "screen_inches", "release_year", "apple_gen", "intel_gen", "amd_gen"),
    categorical=("brand", "cpu_vendor", "cpu_tier", "gpu_class"))
_TEXT_FLAGS = tuple(f"acc_{a}" for a in ACCESSORIES) + tuple(f"flag_{f}" for f in RED_FLAGS)
FEATURE_SETS: dict[str, FeatureSet] = {
    "specs": _SPECS,
    "+label": _SPECS.plus(categorical=("carousell_condition",)),
    "+text": _SPECS.plus(categorical=("carousell_condition", "condition_text", "import_type"),
                         numeric=("battery_health_pct", "warranty_months_left"), flags=_TEXT_FLAGS),
    "+photos": _SPECS.plus(categorical=("carousell_condition", "condition_text", "import_type", "condition_visual"),
                           numeric=("battery_health_pct", "warranty_months_left"), flags=_TEXT_FLAGS),
}


# --------------------------------------------------------------------------------------------------
# data preparation
# --------------------------------------------------------------------------------------------------
def _clean(value: Any) -> str | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    text = str(value).strip()
    return text or None


def prepare_frame(raw: pd.DataFrame, gen_medians: dict[str, float] | None = None) -> tuple[pd.DataFrame, dict[str, float]]:
    """Raw feature rows -> model-ready columns. `gen_medians` come from training and are reused at predict time."""
    df = raw.reset_index(drop=True).copy()
    for col in (*NUMERIC_RAW, *TEXT_RAW, *(c for fs in FEATURE_SETS.values() for c in fs.flags)):
        if col not in df:
            df[col] = np.nan
    for col in NUMERIC_RAW:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    title_year = pd.Series([year_from_text(_clean(t)) for t in df["title"]], dtype="float64")
    df["release_year"] = df["release_year"].fillna(title_year)
    df["log2_ram"] = np.log2(df["ram_gb"].where(df["ram_gb"] > 0))
    df["log2_storage"] = np.log2(df["storage_gb"].where(df["storage_gb"] > 0))

    derived = [derive_cpu(_clean(r["cpu_family"]), _clean(r["cpu_tier"]), _clean(r["title"])) for _, r in df.iterrows()]
    df["cpu_vendor"] = [v or "unknown" for v, _ in derived]
    gen = pd.Series([g if g is not None else np.nan for _, g in derived], dtype="float64")

    if gen_medians is None:
        gen_medians = {v: float(gen[df["cpu_vendor"] == v].median()) for v in VENDORS
                       if gen[df["cpu_vendor"] == v].notna().any()}
    filled = gen.copy()
    for vendor, median in gen_medians.items():
        filled[(df["cpu_vendor"] == vendor) & filled.isna()] = median
    for vendor in VENDORS:   # one generation column per vendor: Apple "5" and Intel "12" are not comparable
        df[f"{vendor}_gen"] = np.where(df["cpu_vendor"] == vendor, filled.fillna(0.0), 0.0)

    for col in ("brand", "cpu_tier", "gpu_class", "import_type", "condition_text", "condition_visual", "carousell_condition"):
        df[col] = [(_clean(v) or "unknown").lower() for v in df[col]]
    for col in (c for fs in FEATURE_SETS.values() for c in fs.flags):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(float)
    return df, gen_medians


def load_features_csvs(paths: Iterable[str | Path]) -> pd.DataFrame:
    """Concatenate extraction CSVs; a listing seen in several pulls is kept once (the latest copy)."""
    frames = [pd.read_csv(p) for p in paths]
    df = pd.concat(frames, ignore_index=True)
    df["listing_id"] = df["listing_id"].astype(str)
    if "condition_label" in df and "carousell_condition" not in df:
        df = df.rename(columns={"condition_label": "carousell_condition"})
    return df.drop_duplicates("listing_id", keep="last").reset_index(drop=True)


def select_training_rows(df: pd.DataFrame) -> tuple[pd.DataFrame, list[tuple[str, int]]]:
    """Keep only listings that are a priceable laptop. Returns the rows and a step-by-step funnel."""
    funnel: list[tuple[str, int]] = [("rows loaded", len(df))]
    d = df.copy()

    def keep(label: str, mask) -> None:
        nonlocal d
        d = d[mask(d)]
        funnel.append((label, len(d)))

    keep("VLM extraction succeeded", lambda x: pd.to_numeric(x["extraction_ok"], errors="coerce").fillna(0) == 1)
    keep("is a laptop (not accessory / wanted / parts / bundle)", lambda x: x["listing_type"] == "laptop")
    keep(f"price >= HK${MIN_PLAUSIBLE_PRICE_HKD:,.0f}", lambda x: pd.to_numeric(x["price_hkd"], errors="coerce") >= MIN_PLAUSIBLE_PRICE_HKD)
    keep("not locked / water-damaged / for parts", lambda x: sum(
        pd.to_numeric(x.get(c, 0), errors="coerce").fillna(0) for c in
        ("flag_icloud_or_mdm_locked", "flag_for_parts", "flag_water_damage")) == 0)
    keep("at least 2 of: brand, chip, RAM, storage known", lambda x: (
        x["brand"].notna().astype(int) + (x["cpu_tier"].notna() | x["cpu_family"].notna()).astype(int)
        + x["ram_gb"].notna().astype(int) + x["storage_gb"].notna().astype(int)) >= 2)
    return d.reset_index(drop=True), funnel


def effective_feature_set(frame: pd.DataFrame, name: str) -> FeatureSet:
    """Drop columns that carry no information in THIS training data (all missing, or a single value).
    Early in the project some fields (e.g. battery health) are simply never stated, and gradient boosting
    cannot bin an all-missing column. The chosen columns are stored in the model, so prediction matches."""
    fs = FEATURE_SETS[name]
    return FeatureSet(
        numeric=tuple(c for c in fs.numeric if frame[c].dropna().nunique() >= 2),
        categorical=tuple(c for c in fs.categorical if frame[c].nunique() >= 2),
        flags=tuple(c for c in fs.flags if frame[c].nunique() >= 2))


# --------------------------------------------------------------------------------------------------
# estimators and cross-validation
# --------------------------------------------------------------------------------------------------
def make_pipeline(kind: str, fs: FeatureSet) -> Pipeline:
    if kind == "naive":
        return Pipeline([("est", DummyRegressor(strategy="median"))])
    onehot = OneHotEncoder(handle_unknown="ignore", min_frequency=3, sparse_output=False)
    if kind == "ridge":
        numeric = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)), ("scale", StandardScaler())])
        estimator = RidgeCV(alphas=np.logspace(-1, 2, 12))
    elif kind == "gbm":
        numeric = "passthrough"   # HistGradientBoosting handles NaN natively
        estimator = HistGradientBoostingRegressor(loss="absolute_error", max_depth=3, learning_rate=0.06, max_iter=200,
                                                  min_samples_leaf=5, l2_regularization=1.0, random_state=0)
    else:
        raise ValueError(f"unknown model kind {kind!r}")
    parts = [("num", numeric, list(fs.numeric)), ("cat", onehot, list(fs.categorical))]
    if fs.flags:
        parts.append(("flag", "passthrough", list(fs.flags)))
    return Pipeline([("prep", ColumnTransformer(parts, remainder="drop")), ("est", estimator)])


@dataclass
class CVResult:
    kind: str
    feature_set: str
    n: int
    mae_hkd: float
    median_ape: float
    median_ape_sd: float        # spread of median APE across CV repeats: how much to trust small differences
    r2_log: float
    oof_log_pred: np.ndarray = field(repr=False, default=None)


def _metrics(price: np.ndarray, log_pred: np.ndarray, y_log: np.ndarray) -> tuple[float, float, float]:
    pred = np.exp(log_pred)
    ape = np.abs(price - pred) / price
    ss_res, ss_tot = np.sum((y_log - log_pred) ** 2), np.sum((y_log - y_log.mean()) ** 2)
    return float(np.mean(np.abs(price - pred))), float(np.median(ape)), float(1 - ss_res / ss_tot) if ss_tot else float("nan")


def cross_validate(frame: pd.DataFrame, kind: str, feature_set: str, *, folds: int = 5, repeats: int = 3, seed: int = 0) -> CVResult:
    """Repeated k-fold on a PREPARED frame (see prepare_frame). Every listing is predicted only by models that never saw it."""
    fs = effective_feature_set(frame, feature_set)
    price = frame["price_hkd"].to_numpy(float)
    y_log = np.log(price)
    X = frame[fs.columns]
    preds, per_repeat_ape = [], []
    for r in range(repeats):
        cv = KFold(n_splits=min(folds, len(frame) // 4), shuffle=True, random_state=seed + r)
        pred = cross_val_predict(make_pipeline(kind, fs), X, y_log, cv=cv)
        preds.append(pred)
        per_repeat_ape.append(_metrics(price, pred, y_log)[1])
    oof = np.mean(preds, axis=0)
    mae, med_ape, r2 = _metrics(price, oof, y_log)
    return CVResult(kind, feature_set, len(frame), mae, med_ape, float(np.std(per_repeat_ape)), r2, oof)


def ablation(frame: pd.DataFrame, kinds=("ridge", "gbm"), *, folds: int = 5, repeats: int = 3) -> list[CVResult]:
    """Naive baseline plus every (model, feature set) pair."""
    results = [cross_validate(frame, "naive", "specs", folds=folds, repeats=repeats)]
    for kind in kinds:
        for name in FEATURE_SETS:
            results.append(cross_validate(frame, kind, name, folds=folds, repeats=repeats))
    return results


# --------------------------------------------------------------------------------------------------
# the trained artefact
# --------------------------------------------------------------------------------------------------
@dataclass
class PriceModel:
    kind: str
    feature_set: str
    columns: list[str]          # the columns actually used (see effective_feature_set)
    pipeline: Pipeline
    gen_medians: dict[str, float]
    resid_low: float            # 10th percentile of out-of-fold log residuals
    resid_high: float           # 90th percentile
    meta: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def fit(cls, frame: pd.DataFrame, gen_medians: dict[str, float], kind: str, feature_set: str, *,
            repeats: int = 3, meta: dict[str, Any] | None = None) -> "PriceModel":
        if len(frame) < MIN_TRAINING_ROWS:
            raise NotEnoughData(f"{len(frame)} usable listings; need at least {MIN_TRAINING_ROWS}. Collect more first.")
        fs = effective_feature_set(frame, feature_set)
        cv = cross_validate(frame, kind, feature_set, repeats=repeats)
        resid = np.log(frame["price_hkd"].to_numpy(float)) - cv.oof_log_pred
        pipeline = make_pipeline(kind, fs).fit(frame[fs.columns], np.log(frame["price_hkd"].to_numpy(float)))
        info = {"trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "n_train": len(frame),
                "cv_median_ape": cv.median_ape, "cv_mae_hkd": cv.mae_hkd, "cv_r2_log": cv.r2_log, **(meta or {})}
        return cls(kind, feature_set, fs.columns, pipeline, gen_medians, float(np.quantile(resid, 0.10)), float(np.quantile(resid, 0.90)), info)

    def predict_rows(self, rows: list[dict[str, Any]]) -> list[FairPrice]:
        frame, _ = prepare_frame(pd.DataFrame(rows), self.gen_medians)
        log_pred = self.pipeline.predict(frame[self.columns])
        return [FairPrice(float(math.exp(p)), float(math.exp(p + self.resid_low)), float(math.exp(p + self.resid_high)))
                for p in log_pred]

    def predict(self, row: dict[str, Any]) -> FairPrice:
        return self.predict_rows([row])[0]

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)


_CACHE: dict[tuple[str, float], PriceModel] = {}


def load_model(path: str | Path) -> PriceModel:
    """Load a trained model (cached until the file changes). Only load files you trained yourself: joblib uses pickle."""
    path = Path(path)
    if not path.is_file():
        raise ModelNotTrainedError(f"No trained model at {path}. Run: python -m scripts.train data/features_laptop.csv")
    key = (str(path), path.stat().st_mtime)
    if key not in _CACHE:
        _CACHE[key] = joblib.load(path)
    return _CACHE[key]


def row_for(listing, features) -> dict[str, Any]:
    """One listing + its extracted features -> the raw row the model expects."""
    return {**features.to_row(), "title": listing.title, "carousell_condition": listing.condition_label}


# --------------------------------------------------------------------------------------------------
# interpretable report for the presentation (statsmodels OLS, robust standard errors)
# --------------------------------------------------------------------------------------------------
def ols_report(frame: pd.DataFrame) -> pd.DataFrame:
    """Semi-log OLS on a PREPARED frame. exp(coef)-1 is the % change in asking price for a one-unit change."""
    import statsmodels.api as sm

    numeric = [c for c in ("log2_ram", "log2_storage", "apple_gen", "intel_gen", "amd_gen", "battery_health_pct")
               if frame[c].notna().mean() >= 0.7 and frame[c].nunique() > 1]
    pieces = [frame[numeric].astype(float)]
    for col in ("condition_text", "import_type", "carousell_condition", "brand"):
        counts = frame[col].value_counts()
        levels = [v for v, n in counts.items() if n >= 5 and v != "unknown"]
        if len(levels) >= 2:
            reference = levels[0]    # most common level is the baseline everything is compared with
            for level in levels[1:]:
                pieces.append(pd.DataFrame({f"{col} = {level} (vs {reference})": (frame[col] == level).astype(float)}))
    X = pd.concat(pieces, axis=1)
    keep = X.notna().all(axis=1)
    X, y = X[keep], np.log(frame.loc[keep, "price_hkd"].astype(float))
    if len(X) < X.shape[1] + 15:
        raise NotEnoughData(f"{len(X)} rows for {X.shape[1]} terms: too few for an OLS table")
    fit = sm.OLS(y, sm.add_constant(X)).fit(cov_type="HC3")
    ci = fit.conf_int()
    out = pd.DataFrame({
        "term": fit.params.index, "coef_log": fit.params.values,
        "pct_effect": np.expm1(fit.params.values), "ci95_low": np.expm1(ci[0].values), "ci95_high": np.expm1(ci[1].values),
        "p_value": fit.pvalues.values})
    out["term"] = out["term"].replace({"log2_ram": "RAM, per doubling", "log2_storage": "storage, per doubling",
                                       "apple_gen": "Apple chip, per generation", "intel_gen": "Intel, per generation",
                                       "amd_gen": "AMD Ryzen, per series", "battery_health_pct": "battery health, per 1 point"})
    return out[out["term"] != "const"].reset_index(drop=True).assign(n_rows=len(X), r2=fit.rsquared)
