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
    1. Load every CSV in config.PREDICTIONS_DIR; check each has config.PREDICTION_COLUMNS.
    2. Same-split check: every file must contain the same set of row_id values as
       config.TEST_FILE (the BiLSTM may be missing the first k rows if no padding;
       if so, compare both models on the common row_ids and say so in the report).
    3. Metrics per model x strategy: Precision, Recall, F1, ROC-AUC, PR-AUC
       (sklearn.metrics.average_precision_score), and the confusion matrix.
       Pick the decision threshold on the VALIDATION set, not the test set; 0.5 is rarely
       right at 0.17% fraud.
    4. Save the table to config.METRICS_DIR / "comparison.csv".
    5. Figures to config.FIGURES_DIR: ROC curves, precision-recall curves, confusion matrices.

WHY PR-AUC MATTERS
    With 0.17% fraud, ROC-AUC looks great for almost any model. PR-AUC and recall at a fixed
    precision are the numbers that actually separate the models; lead with them.
"""

from src import config


def load_predictions():
    # TODO (Manya): return {"lightgbm_smote": df, ...}
    raise NotImplementedError


def check_same_split(predictions) -> None:
    # TODO (Manya)
    raise NotImplementedError


def compute_metrics(predictions):
    # TODO (Manya): return a DataFrame, one row per model x strategy
    raise NotImplementedError


def make_figures(predictions) -> None:
    # TODO (Manya)
    raise NotImplementedError


def main() -> None:
    predictions = load_predictions()
    check_same_split(predictions)
    compute_metrics(predictions).to_csv(config.METRICS_DIR / "comparison.csv", index=False)
    make_figures(predictions)


if __name__ == "__main__":
    main()
