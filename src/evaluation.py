"""
MODULE 5: Evaluation & Comparison
OWNER: Manya
RUN:   python -m src.evaluation
RUNS LAST: scores every predictions file in results/predictions/ (LightGBM now, BiLSTM once it lands).

WHAT IT DOES
    1. Loads every test CSV in config.PREDICTIONS_DIR and its validation twin in
       config.VAL_PREDICTIONS_DIR, and checks the columns are config.PREDICTION_COLUMNS.
       Files starting with "paysim_" are kept in a separate group.
    2. Same-split check: within each group, every model must score the same row_ids; validation
       and test must not overlap; if the processed parquet files are present, the row_ids must
       match them exactly.
    3. Picks one decision threshold per model on VALIDATION (the threshold with the best F1),
       then applies it unchanged to the test set.
    4. Writes config.METRICS_DIR / "comparison.csv" (ULB) and "paysim_results.csv" (PaySim):
       Precision, Recall, F1, ROC-AUC, PR-AUC with a bootstrap 95% interval, confusion matrix.
    5. Writes ROC curves, precision-recall curves, confusion matrices and a threshold plot
       to config.FIGURES_DIR.

WHY PR-AUC LEADS
    With 0.17% fraud, ROC-AUC looks excellent for almost any model. PR-AUC and the
    precision/recall at the chosen threshold are what separate the models.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src import config

PAYSIM_PREFIX = "paysim_"
BOOTSTRAP_ROUNDS = 1000


def load_predictions(split: str) -> dict[str, pd.DataFrame]:
    folder = config.PREDICTIONS_DIR if split == "test" else config.VAL_PREDICTIONS_DIR
    predictions = {}
    for path in sorted(folder.glob("*.csv")):
        frame = pd.read_csv(path)
        if list(frame.columns) != config.PREDICTION_COLUMNS:
            raise ValueError(f"{path.name}: columns {list(frame.columns)}, expected {config.PREDICTION_COLUMNS}")
        if frame["row_id"].duplicated().any():
            raise ValueError(f"{path.name}: duplicate row_id values")
        predictions[path.stem] = frame
    return predictions


def split_paysim(predictions: dict[str, pd.DataFrame]):
    ulb = {name: frame for name, frame in predictions.items() if not name.startswith(PAYSIM_PREFIX)}
    paysim = {name: frame for name, frame in predictions.items() if name.startswith(PAYSIM_PREFIX)}
    return ulb, paysim


def _reference_row_ids(group: str, split: str):
    files = {
        ("ulb", "val"): config.VAL_FILE,
        ("ulb", "test"): config.TEST_FILE,
        ("paysim", "val"): config.PAYSIM_VAL_FILE,
        ("paysim", "test"): config.PAYSIM_TEST_FILE,
    }
    path = files[(group, split)]
    if not path.exists():
        return None
    return set(pd.read_parquet(path, columns=["row_id"])["row_id"])


def check_same_split(predictions: dict[str, pd.DataFrame], split: str, group: str) -> None:
    if not predictions:
        return
    names = list(predictions)
    expected = set(predictions[names[0]]["row_id"])
    for name in names[1:]:
        if set(predictions[name]["row_id"]) != expected:
            raise ValueError(f"{split}: {name} does not score the same rows as {names[0]}")

    reference = _reference_row_ids(group, split)
    if reference is None:
        print(f"  {group} {split}: processed file not found, checked models against each other only")
    elif reference != expected:
        raise ValueError(f"{group} {split}: row_ids differ from the processed {split} file")
    print(f"  {group} {split}: {len(names)} files, {len(expected):,} rows each, same rows")


def check_no_overlap(val_predictions, test_predictions, group: str) -> None:
    if not val_predictions or not test_predictions:
        return
    val_ids = set(next(iter(val_predictions.values()))["row_id"])
    test_ids = set(next(iter(test_predictions.values()))["row_id"])
    if val_ids & test_ids:
        raise ValueError(f"{group}: {len(val_ids & test_ids)} rows appear in both validation and test")
    print(f"  {group}: validation and test do not overlap")


def choose_thresholds(val_predictions: dict[str, pd.DataFrame]) -> dict[str, float]:
    thresholds = {}
    for name, frame in val_predictions.items():
        precision, recall, cutoffs = precision_recall_curve(frame["y_true"], frame["y_score"])
        f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
        thresholds[name] = float(cutoffs[np.argmax(f1)])
    return thresholds


def _bootstrap_pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, float]:
    rng = np.random.default_rng(config.RANDOM_STATE)
    scores = []
    for _ in range(BOOTSTRAP_ROUNDS):
        sample = rng.integers(0, len(y_true), len(y_true))
        if y_true[sample].sum() > 0:
            scores.append(average_precision_score(y_true[sample], y_score[sample]))
    return float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))


def _model_and_strategy(name: str) -> tuple[str, str]:
    for strategy in config.IMBALANCE_STRATEGIES:
        if name.endswith(f"_{strategy}"):
            return name[: -len(strategy) - 1], strategy
    return name, ""


def compute_metrics(test_predictions: dict[str, pd.DataFrame], thresholds: dict[str, float]) -> pd.DataFrame:
    rows = []
    for name, frame in test_predictions.items():
        y_true = frame["y_true"].to_numpy()
        y_score = frame["y_score"].to_numpy()
        y_pred = (y_score >= thresholds[name]).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        low, high = _bootstrap_pr_auc(y_true, y_score)
        model, strategy = _model_and_strategy(name)
        rows.append({
            "model": model,
            "strategy": strategy,
            "threshold": thresholds[name],
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred),
            "f1": f1_score(y_true, y_pred),
            "roc_auc": roc_auc_score(y_true, y_score),
            "pr_auc": average_precision_score(y_true, y_score),
            "pr_auc_ci_low": low,
            "pr_auc_ci_high": high,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "alerts_per_10k": 10_000 * (tp + fp) / len(y_true),
        })
    columns = ["model", "strategy", "threshold", "precision", "recall", "f1", "roc_auc", "pr_auc",
               "pr_auc_ci_low", "pr_auc_ci_high", "tp", "fp", "fn", "tn", "alerts_per_10k"]
    return pd.DataFrame(rows, columns=columns).sort_values("pr_auc", ascending=False).reset_index(drop=True)


def _label(name: str) -> str:
    model, strategy = _model_and_strategy(name)
    model = {"lightgbm": "LightGBM", "bilstm": "BiLSTM", "paysim_lightgbm": "LightGBM (PaySim)"}.get(model, model)
    return f"{model}, {strategy.replace('_', ' ')}" if strategy else model


def make_figures(test_predictions, thresholds, val_predictions=None, prefix: str = "") -> None:
    if not test_predictions:
        return
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    fig, (roc_ax, pr_ax) = plt.subplots(1, 2, figsize=(12, 5))
    for name, frame in test_predictions.items():
        fpr, tpr, _ = roc_curve(frame["y_true"], frame["y_score"])
        roc_ax.plot(fpr, tpr, label=f"{_label(name)} (AUC {roc_auc_score(frame['y_true'], frame['y_score']):.3f})")
        precision, recall, _ = precision_recall_curve(frame["y_true"], frame["y_score"])
        pr_ax.plot(recall, precision,
                   label=f"{_label(name)} (AP {average_precision_score(frame['y_true'], frame['y_score']):.3f})")
    roc_ax.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1)
    roc_ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves (test set)")
    base_rate = next(iter(test_predictions.values()))["y_true"].mean()
    pr_ax.axhline(base_rate, linestyle="--", color="grey", linewidth=1, label=f"Fraud rate ({base_rate:.4f})")
    pr_ax.set(xlabel="Recall", ylabel="Precision", title="Precision-recall curves (test set)")
    for ax in (roc_ax, pr_ax):
        ax.legend(fontsize=8, loc="lower right" if ax is roc_ax else "lower left")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / f"{prefix}roc_pr_curves.png", dpi=200)
    plt.close(fig)

    count = len(test_predictions)
    columns = min(count, 2)
    rows = int(np.ceil(count / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(5 * columns, 4.2 * rows), squeeze=False)
    for ax, (name, frame) in zip(axes.flat, test_predictions.items()):
        y_pred = (frame["y_score"] >= thresholds[name]).astype(int)
        matrix = confusion_matrix(frame["y_true"], y_pred, labels=[0, 1])
        ax.imshow(np.log1p(matrix), cmap="Blues")
        for (i, j), value in np.ndenumerate(matrix):
            ax.text(j, i, f"{value:,}", ha="center", va="center",
                    color="white" if np.log1p(value) > np.log1p(matrix).max() / 2 else "black", fontsize=12)
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Legit", "Fraud"], yticklabels=["Legit", "Fraud"],
               xlabel="Predicted", ylabel="Actual", title=f"{_label(name)}\nthreshold {thresholds[name]:.3f}")
    for ax in axes.flat[count:]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / f"{prefix}confusion_matrices.png", dpi=200)
    plt.close(fig)

    if val_predictions:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for name, frame in val_predictions.items():
            precision, recall, cutoffs = precision_recall_curve(frame["y_true"], frame["y_score"])
            f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
            ax.plot(cutoffs, f1, label=_label(name))
            ax.axvline(thresholds[name], color=ax.lines[-1].get_color(), linestyle=":", linewidth=1)
        ax.set(xlabel="Decision threshold", ylabel="F1 (validation)", title="Threshold selection on the validation set")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(config.FIGURES_DIR / f"{prefix}threshold_selection.png", dpi=200)
        plt.close(fig)


def main() -> None:
    val_ulb, val_paysim = split_paysim(load_predictions("val"))
    test_ulb, test_paysim = split_paysim(load_predictions("test"))
    missing_val = (set(test_ulb) | set(test_paysim)) - (set(val_ulb) | set(val_paysim))
    if missing_val:
        raise ValueError(f"No validation predictions for: {sorted(missing_val)}")

    print("Checking splits")
    for group, val_group, test_group in [("ulb", val_ulb, test_ulb), ("paysim", val_paysim, test_paysim)]:
        check_same_split(val_group, "val", group)
        check_same_split(test_group, "test", group)
        check_no_overlap(val_group, test_group, group)

    thresholds = choose_thresholds({**val_ulb, **val_paysim})
    config.METRICS_DIR.mkdir(parents=True, exist_ok=True)
    comparison = compute_metrics(test_ulb, thresholds)
    paysim = compute_metrics(test_paysim, thresholds)
    comparison.to_csv(config.METRICS_DIR / "comparison.csv", index=False)
    paysim.to_csv(config.METRICS_DIR / "paysim_results.csv", index=False)

    make_figures(test_ulb, thresholds, {name: val_ulb[name] for name in test_ulb})
    make_figures(test_paysim, thresholds, {name: val_paysim[name] for name in test_paysim}, prefix="paysim_")

    pd.set_option("display.width", 200)
    print("\nULB test results (threshold chosen on validation):")
    print(comparison.round(4).to_string(index=False))
    print("\nPaySim test results:")
    print(paysim.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
