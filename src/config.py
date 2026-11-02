"""
Shared configuration: paths, constants, and the file "contracts" between modules.

Everyone imports from here instead of hard-coding paths, so the pipeline stays in sync.
Changing anything in this file affects the whole team: announce it in the group chat first.
"""

from pathlib import Path

# ---------- Paths ----------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_CSV = DATA_DIR / "creditcard.csv"
PAYSIM_CSV = DATA_DIR / "paysim.csv"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "saved_models"
RESULTS_DIR = ROOT / "results"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"
METRICS_DIR = RESULTS_DIR / "metrics"
FIGURES_DIR = RESULTS_DIR / "figures"

# ---------- Dataset ----------
TARGET = "Class"                        # 1 = fraud, 0 = legitimate
COLS_TO_SCALE = ["Time", "Amount"]      # V1-V28 are already PCA-transformed
PAYSIM_COLS_TO_SCALE = ["amount"]

# ---------- Reproducibility ----------
RANDOM_STATE = 42

# ---------- Split ----------
# Test set is touched ONCE, for final evaluation. Tuning / early stopping uses the validation set.
# (The reference repo validated on the test set; that is the leakage we are fixing.)
TEST_SIZE = 0.20
VAL_SIZE = 0.25                         # fraction of the remaining 80%, so 20% overall (60/20/20)

# ---------- File contracts (who writes -> who reads) ----------
# preprocessing.py -> everyone
TRAIN_FILE = PROCESSED_DIR / "train.parquet"
VAL_FILE = PROCESSED_DIR / "val.parquet"
TEST_FILE = PROCESSED_DIR / "test.parquet"

# paysim_preprocessing.py -> PaySim LightGBM experiment
PAYSIM_TRAIN_FILE = PROCESSED_DIR / "paysim_train.parquet"
PAYSIM_VAL_FILE = PROCESSED_DIR / "paysim_val.parquet"
PAYSIM_TEST_FILE = PROCESSED_DIR / "paysim_test.parquet"

# imbalance.py -> model trainers. One file per strategy, e.g. train_smote.parquet
IMBALANCE_STRATEGIES = ["none", "smote", "undersample", "class_weight"]


def balanced_train_file(strategy: str) -> Path:
    return PROCESSED_DIR / f"train_{strategy}.parquet"


# model trainers -> evaluation.py / explainability.py
# Each predictions CSV has exactly these columns, one row per TEST transaction:
#   row_id  : original row index from creditcard.csv
#   y_true  : true label (0/1)
#   y_score : predicted fraud probability in [0, 1]
PREDICTION_COLUMNS = ["row_id", "y_true", "y_score"]


def predictions_file(model: str, strategy: str) -> Path:
    """e.g. predictions_file("lightgbm", "smote") -> results/predictions/lightgbm_smote.csv"""
    return PREDICTIONS_DIR / f"{model}_{strategy}.csv"
