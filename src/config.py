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
VAL_PREDICTIONS_DIR = PREDICTIONS_DIR / "val"
METRICS_DIR = RESULTS_DIR / "metrics"
FIGURES_DIR = RESULTS_DIR / "figures"

# ---------- Dataset ----------
TARGET = "Class"                        # 1 = fraud, 0 = legitimate
COLS_TO_SCALE = ["Time", "Amount"]      # V1-V28 are already PCA-transformed
PAYSIM_TARGET = "isFraud"               # 1 = fraud, 0 = legitimate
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
CLASS_WEIGHTS_FILE = PROCESSED_DIR / "class_weights.json"


def balanced_train_file(strategy: str) -> Path:
    return PROCESSED_DIR / f"train_{strategy}.parquet"


# bilstm_model/sequences.py -> bilstm_model/train.py
WINDOW_LENGTHS = [5, 10, 20]            # k values compared in the window-length study
WINDOW_STUDY_FILE = METRICS_DIR / "window_length_study.csv"

# Model names used in the file contracts below
LIGHTGBM = "lightgbm"
BILSTM = "bilstm"
PAYSIM_LIGHTGBM = "paysim_lightgbm"     # kept separate so PaySim never overwrites the ULB files


# model trainers -> explainability.py
def model_file(model: str, strategy: str, suffix: str = "joblib") -> Path:
    """e.g. model_file("paysim_lightgbm", "class_weight") -> saved_models/paysim_lightgbm_class_weight.joblib"""
    return MODELS_DIR / f"{model}_{strategy}.{suffix}"


# model trainers -> evaluation.py / explainability.py
# Each model writes TWO predictions CSVs, one for the test split and one for the validation split.
# evaluation.py picks the decision threshold on the validation file and reports on the test file.
# Each CSV has exactly these columns, one row per transaction in that split:
#   row_id  : original row index from the raw CSV
#   y_true  : true label (0/1)
#   y_score : predicted fraud probability in [0, 1]
PREDICTION_COLUMNS = ["row_id", "y_true", "y_score"]


def predictions_file(model: str, strategy: str, split: str = "test") -> Path:
    """
    predictions_file("lightgbm", "smote")        -> results/predictions/lightgbm_smote.csv
    predictions_file("lightgbm", "smote", "val") -> results/predictions/val/lightgbm_smote.csv
    """
    if split not in ("test", "val"):
        raise ValueError(f"split must be 'test' or 'val', got {split!r}")
    folder = PREDICTIONS_DIR if split == "test" else VAL_PREDICTIONS_DIR
    return folder / f"{model}_{strategy}.csv"
