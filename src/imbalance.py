"""
MODULE 2: Class Imbalance Handling
OWNER: Siddarthan
RUN:   python -m src.imbalance

Only ~0.17% of transactions are fraud. This module builds the balanced TRAINING sets
and compares the strategies on the VALIDATION set.

Outputs
    data/processed/train_none.parquet         unchanged train set (baseline)
    data/processed/train_smote.parquet        SMOTE-oversampled train set
    data/processed/train_undersample.parquet  randomly undersampled train set
    data/processed/class_weights.json         weights for class weighting (no resampling)
    results/metrics/imbalance_comparison.csv  validation scores per model and strategy

Rules
    - Only the TRAIN set is resampled. Validation and test are never touched.
    - row_id and Time_raw are not features. They are left out of SMOTE / undersampling,
      so train_smote and train_undersample only have the feature columns plus Class.
    - There is no train_class_weight.parquet. Class weighting uses the normal
      train.parquet together with class_weights.json.
"""

import json

import lightgbm as lgb
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
import numpy as np
from sklearn.utils.class_weight import compute_class_weight

from src import config

# Columns that identify a row but are not model features.
NON_FEATURE_COLS = ["row_id", "Time_raw"]


def load_train() -> pd.DataFrame:
    return pd.read_parquet(config.TRAIN_FILE)


def feature_columns(df: pd.DataFrame) -> list:
    """All columns except the label, row_id and Time_raw."""
    return [c for c in df.columns if c != config.TARGET and c not in NON_FEATURE_COLS]


def compute_class_weights(train: pd.DataFrame) -> dict:
    """Class weights from the train labels, in the formats the other modules need."""
    y = train[config.TARGET].to_numpy()
    w = compute_class_weight("balanced", classes=np.array([0, 1]), y=y)
    n_neg = int((y == 0).sum())
    n_pos = int((y == 1).sum())
    return {
        # sklearn / Keras style: {class: weight}. JSON turns the keys into strings,
        # so convert them with int(k) before passing to Keras model.fit(class_weight=...).
        "class_weight": {"0": float(w[0]), "1": float(w[1])},
        # LightGBM style: weight of the fraud class relative to the normal class.
        "scale_pos_weight": n_neg / n_pos,
        "n_negative": n_neg,
        "n_positive": n_pos,
    }


def apply_strategy(train: pd.DataFrame, strategy: str):
    """
    Returns the training data for a strategy.
      none / smote / undersample -> a DataFrame (also saved to balanced_train_file)
      class_weight               -> the weights dict (also saved to CLASS_WEIGHTS_FILE)
    """
    if strategy == "none":
        out = train.copy()

    elif strategy in ("smote", "undersample"):
        feats = feature_columns(train)
        X = train[feats]
        y = train[config.TARGET]
        if strategy == "smote":
            sampler = SMOTE(random_state=config.RANDOM_STATE)
        else:
            sampler = RandomUnderSampler(random_state=config.RANDOM_STATE)
        X_res, y_res = sampler.fit_resample(X, y)
        out = X_res.copy()
        out[config.TARGET] = y_res.to_numpy()
        # Shuffle so the classes are not stacked in blocks.
        out = out.sample(frac=1, random_state=config.RANDOM_STATE).reset_index(drop=True)

    elif strategy == "class_weight":
        weights = compute_class_weights(train)
        config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        with open(config.CLASS_WEIGHTS_FILE, "w") as f:
            json.dump(weights, f, indent=2)
        print(f"[class_weight] weights saved to {config.CLASS_WEIGHTS_FILE}")
        print(f"               {weights}")
        return weights

    else:
        raise ValueError(f"Unknown strategy: {strategy!r}")

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out.to_parquet(config.balanced_train_file(strategy), index=False)
    counts = out[config.TARGET].value_counts().to_dict()
    print(f"[{strategy}] rows={len(out)} class counts={counts}")
    return out


def _make_model(name: str, scale_pos_weight=None):
    """The same quick models for every strategy, so only the strategy changes."""
    if name == "lightgbm":
        # min_child_weight=20 stops leaves from forming around a single heavily-weighted
        # fraud row. Without it, class weighting (weight ~578) overfits badly. The value was
        # picked on the validation set and is the same for every strategy.
        params = dict(n_estimators=200, learning_rate=0.05, num_leaves=31,
                      min_child_weight=20, random_state=config.RANDOM_STATE, verbose=-1)
        if scale_pos_weight is not None:
            params["scale_pos_weight"] = scale_pos_weight
        return lgb.LGBMClassifier(**params)
    if name == "logistic_regression":
        cw = None
        if scale_pos_weight is not None:
            cw = {0: 1.0, 1: scale_pos_weight}
        return LogisticRegression(max_iter=2000, class_weight=cw,
                                  random_state=config.RANDOM_STATE)
    raise ValueError(name)


def compare_strategies() -> None:
    """Quick model per strategy, scored on the VALIDATION set only."""
    train = load_train()
    val = pd.read_parquet(config.VAL_FILE)
    feats = feature_columns(train)
    X_val, y_val = val[feats], val[config.TARGET]

    weights = compute_class_weights(train)
    rows = []
    for strategy in config.IMBALANCE_STRATEGIES:
        if strategy == "class_weight":
            data = train   # no resampling, the weight goes into the model instead
            spw = weights["scale_pos_weight"]
        else:
            data = pd.read_parquet(config.balanced_train_file(strategy))
            spw = None
        X_tr, y_tr = data[feats], data[config.TARGET]

        for model_name in ("lightgbm", "logistic_regression"):
            model = _make_model(model_name, spw)
            model.fit(X_tr, y_tr)
            score = model.predict_proba(X_val)[:, 1]
            pred = (score >= 0.5).astype(int)
            rows.append({
                "model": model_name,
                "strategy": strategy,
                "pr_auc": average_precision_score(y_val, score),
                "roc_auc": roc_auc_score(y_val, score),
                "precision_at_0.5": precision_score(y_val, pred, zero_division=0),
                "recall_at_0.5": recall_score(y_val, pred),
                "f1_at_0.5": f1_score(y_val, pred, zero_division=0),
            })
            print(f"[compare] {model_name:20s} {strategy:12s} "
                  f"PR-AUC={rows[-1]['pr_auc']:.4f} recall={rows[-1]['recall_at_0.5']:.4f}")

    result = pd.DataFrame(rows).round(4)
    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = config.METRICS_DIR / "imbalance_comparison.csv"
    result.to_csv(out_path, index=False)
    print(f"\nSaved {out_path}")
    print(result.to_string(index=False))


def main() -> None:
    train = load_train()
    print(f"Train: {len(train)} rows, class counts {train[config.TARGET].value_counts().to_dict()}")
    for strategy in config.IMBALANCE_STRATEGIES:
        apply_strategy(train, strategy)
    compare_strategies()


if __name__ == "__main__":
    main()
