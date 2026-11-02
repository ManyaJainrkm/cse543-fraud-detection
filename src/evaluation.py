"""
MODULE 5: Evaluation & Comparison
OWNER: Manya
RUN:   python -m src.evaluation
RUNS LAST: needs prediction files from Tejas and Swati.
EARLY-WEEK TASK: own the shared results format (config.PREDICTION_COLUMNS / config.predictions_file)
                 and confirm it with Tejas and Swati before they write predictions.

GOAL
    Compare both models fairly on the IDENTICAL test set and produce the tables and figures
    for the report and presentation. Fixes the reference repo's leakage and vague results.

WHAT YOU NEED TO IMPLEMENT
    1. Load the CSVs in config.PREDICTIONS_DIR (test) and config.VAL_PREDICTIONS_DIR (validation);
       check each has config.PREDICTION_COLUMNS. Files starting with "paysim_" go in a separate group.
    2. Same-split check: every ULB test file must contain the same set of row_id values as
       config.TEST_FILE, and every ULB validation file the same as config.VAL_FILE
       (the BiLSTM may be missing rows too early to have a full window; if so, compare both
       models on the common row_ids and say so in the report).
       PaySim files are checked against config.PAYSIM_TEST_FILE and PAYSIM_VAL_FILE instead.
    3. Metrics per model x strategy: Precision, Recall, F1, ROC-AUC, PR-AUC
       (sklearn.metrics.average_precision_score), and the confusion matrix.
       Pick the decision threshold on the VALIDATION predictions, then apply it to the test
       predictions; 0.5 is rarely right at 0.17% fraud.
    4. Save the ULB table to config.METRICS_DIR / "comparison.csv".
       Save PaySim to config.METRICS_DIR / "paysim_results.csv". Different dataset, so don't rank
       it against the ULB results.
    5. Figures to config.FIGURES_DIR: ROC curves, precision-recall curves, confusion matrices.

WHY PR-AUC MATTERS
    With 0.17% fraud, ROC-AUC looks great for almost any model. PR-AUC and recall at a fixed
    precision are the numbers that actually separate the models; lead with them.
"""

from src import config


def load_predictions(split: str):
    # TODO (Manya): return {"lightgbm_smote": df, ...} for split "test" or "val"
    raise NotImplementedError


def check_same_split(predictions, split: str) -> None:
    # TODO (Manya)
    raise NotImplementedError


def choose_thresholds(val_predictions):
    # TODO (Manya): return {"lightgbm_smote": threshold, ...}, chosen on validation only
    raise NotImplementedError


def compute_metrics(test_predictions, thresholds):
    # TODO (Manya): return a DataFrame, one row per model x strategy
    raise NotImplementedError


def make_figures(test_predictions, thresholds) -> None:
    # TODO (Manya)
    raise NotImplementedError


def split_paysim(predictions):
    # TODO (Manya): return (ulb_predictions, paysim_predictions)
    raise NotImplementedError


def main() -> None:
    val_ulb, val_paysim = split_paysim(load_predictions("val"))
    test_ulb, test_paysim = split_paysim(load_predictions("test"))
    check_same_split({**val_ulb, **val_paysim}, "val")
    check_same_split({**test_ulb, **test_paysim}, "test")

    thresholds = choose_thresholds({**val_ulb, **val_paysim})
    compute_metrics(test_ulb, thresholds).to_csv(config.METRICS_DIR / "comparison.csv", index=False)
    compute_metrics(test_paysim, thresholds).to_csv(config.METRICS_DIR / "paysim_results.csv", index=False)
    make_figures(test_ulb, thresholds)


if __name__ == "__main__":
    main()
