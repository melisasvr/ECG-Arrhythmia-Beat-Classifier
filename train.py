"""Step 5: train Logistic Regression, Random Forest and XGBoost.

Tuning uses patient-grouped CV (GroupKFold) on DS1 only. DS2 is never touched here,
so picking the "best" model does not leak the test set.

Usage:
    python train.py                 # full run
    python train.py --quick         # fewer folds/trees, handy for a first pass
    python train.py --models logreg random_forest
"""
from __future__ import annotations

import argparse
import itertools
import json
import shutil
import time

import joblib
import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold

import config as cfg
from classifier import make_model
from data import feature_columns, load_features, split_ds1_ds2

# Small grids on purpose: this has to finish on a laptop CPU in a reasonable time.
GRIDS = {
    "logreg": {"C": [0.1, 1.0, 10.0], "weight_power": [0.5, 1.0]},
    "random_forest": {"max_depth": [12, None], "weight_power": [0.5, 1.0]},
    "xgboost": {"max_depth": [4, 6], "weight_power": [0.5, 1.0]},
}
FIXED = {
    "logreg": {},
    "random_forest": {"n_estimators": 200, "min_samples_leaf": 2},
    "xgboost": {"n_estimators": 200, "learning_rate": 0.1},
}


def combos(grid: dict) -> list[dict]:
    keys = list(grid)
    return [dict(zip(keys, vals)) for vals in itertools.product(*grid.values())]


def grouped_cv_score(kind: str, params: dict, X: np.ndarray, y: np.ndarray,
                     groups: np.ndarray, n_splits: int) -> float:
    """Macro-F1 on N/S/V/F from pooled out-of-fold predictions.

    Pooling the predictions from all folds is steadier than averaging per-fold scores,
    because a single fold can easily contain no S or F beats at all.
    """
    oof = np.empty(len(y), dtype="<U1")
    for tr, va in GroupKFold(n_splits=n_splits).split(X, y, groups):
        oof[va] = make_model(kind, params).fit(X[tr], y[tr]).predict(X[va])
    return f1_score(y, oof, labels=cfg.CORE_CLASSES, average="macro", zero_division=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="3 folds, fewer trees, one class-weight setting")
    ap.add_argument("--models", nargs="+", default=["logreg", "random_forest", "xgboost"])
    args = ap.parse_args()

    np.random.seed(cfg.SEED)
    cfg.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_features()
    train, test = split_ds1_ds2(df)
    feat_cols = feature_columns(df)
    X = train[feat_cols].to_numpy(dtype=float)
    y = train["label"].to_numpy()
    groups = train["record"].to_numpy()

    print(f"DS1 train: {len(train)} beats from {train['record'].nunique()} records")
    print("Class counts:", train["label"].value_counts().to_dict())
    print(f"DS2 test : {len(test)} beats (kept untouched until evaluate.py)\n")

    n_splits = 3 if args.quick else 5
    summary: dict = {"feature_names": feat_cols, "n_splits": n_splits, "models": {}}

    for kind in args.models:
        if kind == "xgboost":
            try:
                import xgboost  # noqa: F401
            except ImportError:
                print("xgboost is not installed, skipping it.\n")
                continue

        grid = dict(GRIDS[kind])
        fixed = dict(FIXED[kind])
        if args.quick:
            grid["weight_power"] = [0.5]
            if "n_estimators" in fixed:
                fixed["n_estimators"] = 80

        print(f"=== {kind}: {len(combos(grid))} setting(s) x {n_splits} folds ===")
        results = []
        for c in combos(grid):
            params = {**fixed, **c}
            t0 = time.time()
            score = grouped_cv_score(kind, params, X, y, groups, n_splits)
            results.append({"params": params, "cv_macro_f1": float(score)})
            print(f"  {c}  ->  CV macro-F1 (N,S,V,F) = {score:.4f}  ({time.time() - t0:.0f}s)")

        best = max(results, key=lambda r: r["cv_macro_f1"])
        print(f"  best: {best['params']}  ({best['cv_macro_f1']:.4f}). Refitting on all of DS1 ...")
        model = make_model(kind, best["params"]).fit(X, y)
        model.feature_names_ = feat_cols
        joblib.dump(model, cfg.ARTIFACTS_DIR / f"{kind}.joblib")
        summary["models"][kind] = {"best_params": best["params"],
                                   "cv_macro_f1": best["cv_macro_f1"],
                                   "all_results": results}
        print()

    if not summary["models"]:
        raise SystemExit("Nothing was trained.")

    best_kind = max(summary["models"], key=lambda k: summary["models"][k]["cv_macro_f1"])
    summary["best_model"] = best_kind
    shutil.copy(cfg.ARTIFACTS_DIR / f"{best_kind}.joblib", cfg.ARTIFACTS_DIR / "best_model.joblib")
    (cfg.ARTIFACTS_DIR / "training_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Best model by grouped CV on DS1: {best_kind}")
    print(f"Saved to {cfg.ARTIFACTS_DIR}/ (best_model.joblib + one file per model)")
    print("Next: python evaluate.py")


if __name__ == "__main__":
    main()
