"""
Builds the small, self-contained data bundle the live demo reads (demo/data/).

Why a bundle: the demo must start in seconds and must not depend on the large shared files.
Everything it shows comes from three sources:
  1. the raw ULB file creditcard.csv, split and scaled exactly as src/preprocessing.py does;
  2. the committed results (predictions, metrics), read from git so the numbers are the reported ones;
  3. one LightGBM model, retrained with the configuration selected in the report (Table 11),
     used only for live scoring and live SHAP explanations.

Run from the repo root:
    python demo/build_demo_data.py [path/to/creditcard.csv]
"""

import io
import json
import os
import subprocess
import sys
from pathlib import Path

import joblib
import lightgbm
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("DEMO_DATA") or ROOT / "demo" / "data")
RANDOM_STATE, TEST_SIZE, VAL_SIZE = 42, 0.20, 0.25            # src/config.py
FEATURES = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]
SELECTED = {"num_leaves": 15, "learning_rate": 0.1, "min_child_samples": 20}   # report Table 11

COMMITTED_TEST = {
    "lgbm_class_weight": "results/predictions/lightgbm_class_weight.csv",
    "lgbm_none": "results/predictions/lightgbm_none.csv",
    "lgbm_smote": "results/predictions/lightgbm_smote.csv",
    "lgbm_undersample": "results/predictions/lightgbm_undersample.csv",
    "bilstm_class_weight": "results/predictions/bilstm_class_weight.csv",
}
COMMITTED_FILES = [
    "results/metrics/comparison.csv",
    "results/metrics/imbalance_comparison.csv",
    "results/metrics/paysim_results.csv",
    "results/metrics/window_length_study.csv",
    "results/metrics/bilstm_history_k5.json",
    "results/metrics/bilstm_history_k10.json",
    "results/metrics/bilstm_history_k20.json",
    "results/metrics/bilstm_shap_summary.json",
]


def from_git(path: str) -> bytes:
    """Read a committed file from git, so the demo never waits on a synced working copy."""
    return subprocess.run(["git", "show", f"HEAD:{path}"], cwd=ROOT, check=True, capture_output=True).stdout


def find_raw_csv() -> Path:
    candidates = [Path(a) for a in sys.argv[1:]] + [ROOT / "data" / "creditcard.csv",
                                                     Path.home() / "Downloads" / "creditcard.csv"]
    for path in candidates:
        if path.exists():
            return path
    sys.exit("creditcard.csv not found; pass its path as an argument.")


def split_and_scale(raw: pd.DataFrame):
    """Same steps and seed as src/preprocessing.py: split(), then scale() fitted on train only."""
    df = raw.copy()
    df["row_id"] = df.index
    df["Time_raw"] = df["Time"]
    df["Amount_raw"] = df["Amount"]
    train_val, test = train_test_split(df, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=df["Class"])
    train, val = train_test_split(train_val, test_size=VAL_SIZE, random_state=RANDOM_STATE,
                                  stratify=train_val["Class"])
    train, val, test = train.copy(), val.copy(), test.copy()
    scaler = StandardScaler()
    train[["Time", "Amount"]] = scaler.fit_transform(train[["Time", "Amount"]])
    val[["Time", "Amount"]] = scaler.transform(val[["Time", "Amount"]])
    test[["Time", "Amount"]] = scaler.transform(test[["Time", "Amount"]])
    return train, val, test


def train_lightgbm(train, val):
    scale_pos_weight = float((train["Class"] == 0).sum() / (train["Class"] == 1).sum())
    model = lightgbm.LGBMClassifier(
        n_estimators=2000, metric="average_precision", subsample=0.8, subsample_freq=1,
        colsample_bytree=0.8, random_state=RANDOM_STATE, verbosity=-1,
        scale_pos_weight=scale_pos_weight, max_delta_step=1.0, **SELECTED)
    model.fit(train[FEATURES], train["Class"], eval_X=(val[FEATURES],), eval_y=(val["Class"],),
              callbacks=[lightgbm.early_stopping(100, verbose=False)])
    return model, scale_pos_weight


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    raw_path = find_raw_csv()
    raw = pd.read_csv(raw_path)
    assert raw.shape == (284_807, 31), raw.shape
    train, val, test = split_and_scale(raw)
    print(f"split: train {len(train):,}, val {len(val):,}, test {len(test):,}")

    # Committed test predictions: check the rebuilt split is exactly the one every model was scored on.
    scores = pd.DataFrame({"row_id": test["row_id"].to_numpy()})
    for name, path in COMMITTED_TEST.items():
        committed = pd.read_csv(io.BytesIO(from_git(path)))
        assert set(committed["row_id"]) == set(test["row_id"]), f"{path}: row_ids differ from the rebuilt split"
        labels = test.set_index("row_id")["Class"].loc[committed["row_id"]].to_numpy()
        assert (labels == committed["y_true"].to_numpy()).all(), f"{path}: labels differ"
        scores = scores.merge(committed[["row_id", "y_score"]].rename(columns={"y_score": name}), on="row_id")
    print("committed predictions: same 56,962 test rows and labels as the rebuilt split")

    model, scale_pos_weight = train_lightgbm(train, val)
    live = model.predict_proba(test[FEATURES])[:, 1]
    scores = scores.merge(pd.DataFrame({"row_id": test["row_id"].to_numpy(), "lgbm_live": live}), on="row_id")
    val_scores = model.predict_proba(val[FEATURES])[:, 1]
    val_pr_auc = average_precision_score(val["Class"], val_scores)
    # Threshold rule of src/evaluation.py: the cut-off with the highest F1 on the validation set.
    precision, recall, cutoffs = precision_recall_curve(val["Class"], val_scores)
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    live_threshold = float(cutoffs[np.argmax(f1)])
    test_pr_auc = average_precision_score(test.set_index("row_id").loc[scores["row_id"], "Class"],
                                          scores["lgbm_live"])
    joblib.dump(model, OUT / "lightgbm_class_weight.joblib")
    print(f"live LightGBM: {model.best_iteration_} trees, val PR-AUC {val_pr_auc:.4f}, test PR-AUC {test_pr_auc:.4f}")

    # Every transaction in time order, for the live replay and the BiLSTM windows (sort as in sequences.py).
    stream = pd.concat([train.assign(split="train"), val.assign(split="val"), test.assign(split="test")])
    stream = stream.sort_values(["Time_raw", "row_id"]).reset_index(drop=True)
    stream[FEATURES] = stream[FEATURES].astype("float32")
    stream = stream[["row_id", "split", "Class", "Time_raw", "Amount_raw", *FEATURES]]
    stream.to_parquet(OUT / "stream.parquet", index=False)
    scores.to_parquet(OUT / "test_scores.parquet", index=False)

    for path in COMMITTED_FILES:
        (OUT / Path(path).name).write_bytes(from_git(path))

    meta = {
        "raw_file": str(raw_path),
        "splits": {name: {"rows": int(len(f)), "frauds": int(f["Class"].sum())}
                   for name, f in [("train", train), ("val", val), ("test", test)]},
        "scale_pos_weight": scale_pos_weight,
        "live_model": {**SELECTED, "trees": int(model.best_iteration_), "threshold": live_threshold,
                       "val_pr_auc": round(float(val_pr_auc), 4), "test_pr_auc": round(float(test_pr_auc), 4)},
        "features": FEATURES,
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"bundle written to {OUT}")


if __name__ == "__main__":
    main()
