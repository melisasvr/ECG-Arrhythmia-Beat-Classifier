"""Step 6: evaluate saved models on DS2 (unseen patients).

Usage:
    python evaluate.py            # metrics, confusion matrices, feature importance
    python evaluate.py --shap     # also SHAP importance (needs `pip install shap`)

Accuracy alone is misleading here: ~90%+ of beats are N, so a model that predicts N
for everything already looks "great". Look at per-class recall/precision and macro-F1.
"""
from __future__ import annotations

import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

import config as cfg
import classifier  # noqa: F401  (lets joblib unpickle BeatClassifier)
from classifier import feature_importance
from data import feature_columns, load_features, split_ds1_ds2


def sens_spec(cm: np.ndarray, i: int) -> tuple[float, float]:
    """One-vs-rest sensitivity and specificity for class index i."""
    tp = cm[i, i]
    fn = cm[i].sum() - tp
    fp = cm[:, i].sum() - tp
    tn = cm.sum() - tp - fn - fp
    return (tp / (tp + fn) if tp + fn else 0.0), (tn / (tn + fp) if tn + fp else 0.0)


def evaluate_model(model, X: np.ndarray, y: np.ndarray) -> dict:
    pred = model.predict(X)
    labels = cfg.CLASSES
    cm = confusion_matrix(y, pred, labels=labels)
    prec, rec, f1, sup = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)

    per_class = {}
    for i, c in enumerate(labels):
        sens, spec = sens_spec(cm, i)
        per_class[c] = {"precision": float(prec[i]), "recall": float(rec[i]), "f1": float(f1[i]),
                        "support": int(sup[i]), "sensitivity": float(sens), "specificity": float(spec)}

    present = [c for c in labels if (y == c).any()]
    return {
        "labels": labels,
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1_core": float(f1_score(y, pred, labels=cfg.CORE_CLASSES, average="macro", zero_division=0)),
        "macro_f1_all": float(f1_score(y, pred, labels=present, average="macro", zero_division=0)),
        "n_beats": int(len(y)),
    }


def save_plots(name: str, m: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = np.array(m["confusion_matrix"], dtype=float)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(m["labels"])), m["labels"])
    ax.set_yticks(range(len(m["labels"])), m["labels"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True (annotation)")
    ax.set_title(f"{name}: DS2 confusion matrix\n(colour = row-normalised, text = counts)")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else "black", fontsize=8)
    fig.tight_layout()
    fig.savefig(cfg.ARTIFACTS_DIR / f"confusion_matrix_{name}.png", dpi=150)
    plt.close(fig)


def shap_importance(model, X: np.ndarray, feat_cols: list[str], n: int = 1000) -> pd.Series | None:
    """Mean |SHAP| per feature for tree models. Returns None if shap is unavailable."""
    try:
        import shap
    except ImportError:
        print("  shap not installed, skipping (pip install shap)")
        return None
    try:
        rng = np.random.default_rng(cfg.SEED)
        Xs = X[rng.choice(len(X), size=min(n, len(X)), replace=False)]
        sv = shap.TreeExplainer(model.estimator).shap_values(Xs)
        if isinstance(sv, list):                      # older shap: list of (n, f), one per class
            vals = np.mean([np.abs(s).mean(axis=0) for s in sv], axis=0)
        else:
            sv = np.abs(np.asarray(sv))
            if sv.ndim == 3:                           # (n, f, k) or (k, n, f)
                vals = sv.mean(axis=(0, 2)) if sv.shape[1] == len(feat_cols) else sv.mean(axis=(0, 1))
            else:
                vals = sv.mean(axis=0)
        return pd.Series(vals, index=feat_cols).sort_values(ascending=False)
    except Exception as exc:
        print(f"  SHAP failed ({exc}), skipping")
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shap", action="store_true", help="also compute SHAP importance (optional)")
    args = ap.parse_args()

    summary = json.loads((cfg.ARTIFACTS_DIR / "training_summary.json").read_text())
    df = load_features()
    _, test = split_ds1_ds2(df)
    feat_cols = feature_columns(df)
    X = test[feat_cols].to_numpy(dtype=float)
    y = test["label"].to_numpy()
    print(f"Evaluating on DS2: {len(test)} beats, {test['record'].nunique()} unseen patients\n")

    all_metrics = {}
    for name in summary["models"]:
        model = joblib.load(cfg.ARTIFACTS_DIR / f"{name}.joblib")
        m = evaluate_model(model, test[model.feature_names_].to_numpy(dtype=float), y)
        all_metrics[name] = m
        save_plots(name, m)
        feature_importance(model, model.feature_names_).to_csv(
            cfg.ARTIFACTS_DIR / f"feature_importance_{name}.csv", header=["importance"], index_label="feature")

        print(f"--- {name} ---")
        print(f"accuracy={m['accuracy']:.4f}  macro-F1 (N,S,V,F)={m['macro_f1_core']:.4f}  "
              f"macro-F1 (all present)={m['macro_f1_all']:.4f}")
        print(pd.DataFrame(m["per_class"]).T[["precision", "recall", "f1", "support"]].round(3).to_string())
        for c in ("S", "V"):
            pc = m["per_class"][c]
            print(f"  {c}: sensitivity={pc['sensitivity']:.3f}  specificity={pc['specificity']:.3f}")
        print()

    (cfg.ARTIFACTS_DIR / "metrics.json").write_text(json.dumps(all_metrics, indent=2))

    if args.shap:
        pick = "xgboost" if "xgboost" in summary["models"] else "random_forest"
        if pick in summary["models"]:
            print(f"SHAP on {pick} ...")
            model = joblib.load(cfg.ARTIFACTS_DIR / f"{pick}.joblib")
            s = shap_importance(model, test[model.feature_names_].to_numpy(dtype=float), model.feature_names_)
            if s is not None:
                s.to_csv(cfg.ARTIFACTS_DIR / f"shap_importance_{pick}.csv", header=["mean_abs_shap"], index_label="feature")
                print("  top 10:", ", ".join(s.index[:10]))

    print("Saved metrics.json, confusion matrices and feature importance to", cfg.ARTIFACTS_DIR)
    print("Reminder: S and F are the hard classes. Expect much lower recall/precision there than for N and V.")


if __name__ == "__main__":
    main()
