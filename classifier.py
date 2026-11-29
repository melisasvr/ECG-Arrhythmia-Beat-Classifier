"""Model wrapper and factory.

This lives in its own module on purpose. joblib stores the class by module path, so if
BeatClassifier were defined inside train.py (run as __main__) the Streamlit app could
not load the saved model later.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler

import config as cfg


def class_sample_weights(y_enc: np.ndarray, power: float) -> np.ndarray:
    """Per-sample weights that counter class imbalance.

    power=1.0 is fully "balanced" weighting (rare classes get huge weights).
    power=0.5 is a softer version (square root). With classes as rare as F and Q,
    full balancing can hurt precision a lot, so `power` is tuned in train.py.
    """
    counts = np.bincount(y_enc)
    per_class = (len(y_enc) / (len(counts) * counts)) ** power
    return per_class[y_enc]


class BeatClassifier:
    """Small wrapper: label encoding, optional scaling and class weights in one object.

    Label encoding is done per fit because XGBoost needs labels 0..K-1 and a CV fold
    can easily miss a very rare class (like Q).
    """

    def __init__(self, kind: str, estimator, scale: bool = False,
                 weight_power: float = 0.5, params: dict | None = None):
        self.kind = kind
        self.estimator = estimator
        self.scale = scale
        self.weight_power = weight_power
        self.params = params or {}
        self.feature_names_: list[str] | None = None

    def _prep(self, X) -> np.ndarray:
        X = np.nan_to_num(np.asarray(X, dtype=float))
        return self.scaler_.transform(X) if self.scale else X

    def fit(self, X, y) -> "BeatClassifier":
        self.le_ = LabelEncoder().fit(y)
        y_enc = self.le_.transform(y)
        X = np.nan_to_num(np.asarray(X, dtype=float))
        if self.scale:
            self.scaler_ = StandardScaler().fit(X)
            X = self.scaler_.transform(X)
        weights = class_sample_weights(y_enc, self.weight_power)
        self.estimator.fit(X, y_enc, sample_weight=weights)
        return self

    @property
    def classes_(self) -> np.ndarray:
        return self.le_.classes_

    def predict_proba(self, X) -> np.ndarray:
        return self.estimator.predict_proba(self._prep(X))

    def predict(self, X) -> np.ndarray:
        return self.le_.inverse_transform(self.estimator.predict(self._prep(X)).astype(int))


def make_model(kind: str, params: dict | None = None) -> BeatClassifier:
    """Build an untrained model. kind: logreg | random_forest | xgboost."""
    p = dict(params or {})
    wp = p.pop("weight_power", 0.5)

    if kind == "logreg":
        est = LogisticRegression(C=p.get("C", 1.0), max_iter=1000, random_state=cfg.SEED)
        return BeatClassifier(kind, est, scale=True, weight_power=wp, params=params)

    if kind == "random_forest":
        est = RandomForestClassifier(
            n_estimators=p.get("n_estimators", 200),
            max_depth=p.get("max_depth"),
            min_samples_leaf=p.get("min_samples_leaf", 2),
            n_jobs=-1,
            random_state=cfg.SEED,
        )
        return BeatClassifier(kind, est, weight_power=wp, params=params)

    if kind == "xgboost":
        from xgboost import XGBClassifier  # optional dependency, imported lazily
        est = XGBClassifier(
            objective="multi:softprob",
            n_estimators=p.get("n_estimators", 200),
            max_depth=p.get("max_depth", 6),
            learning_rate=p.get("learning_rate", 0.1),
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            n_jobs=-1,
            random_state=cfg.SEED,
            eval_metric="mlogloss",
        )
        return BeatClassifier(kind, est, weight_power=wp, params=params)

    raise ValueError(f"Unknown model kind: {kind}")


def feature_importance(model: BeatClassifier, feature_names: list[str]) -> pd.Series:
    """Importance per feature, sorted high to low (impurity/gain for trees, |coef| for LR)."""
    est = model.estimator
    if hasattr(est, "feature_importances_"):
        values = np.asarray(est.feature_importances_, dtype=float)
    else:  # logistic regression on standardised features, so coefficients are comparable
        values = np.abs(est.coef_).mean(axis=0)
    return pd.Series(values, index=feature_names).sort_values(ascending=False)
