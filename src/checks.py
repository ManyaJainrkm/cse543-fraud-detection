"""
MODULE 7: Pipeline Checks
OWNER: Kanishq
RUN:   python -m src.checks
RUNS ANY TIME: checks whichever shared files exist so far and skips the rest.

GOAL
    Catch broken handoffs before they spread. Seven people pass files to each other, and one
    wrong column or overlapping split would silently invalidate everyone's results downstream.
    This is our version of tests: run it before opening a PR, and after downloading from Drive.

WHAT YOU NEED TO IMPLEMENT
    1. check_processed(): config.TRAIN_FILE, VAL_FILE, TEST_FILE
         - row and fraud counts match EXPECTED_ULB (the counts Vaibhav posted)
         - columns: Time, V1-V28, Amount, Class, row_id, Time_raw
         - no row_id appears in more than one split
    2. check_balanced(): config.balanced_train_file(strategy) and config.CLASS_WEIGHTS_FILE
         - "smote" and "undersample" have only feature columns + Class (no row_id, no Time_raw)
         - "none" is identical to config.TRAIN_FILE
         - class_weights.json has "class_weight" and "scale_pos_weight"
    3. check_predictions(split): every CSV for "test" and "val" (see config.predictions_file)
         - exactly config.PREDICTION_COLUMNS, no duplicate row_id
         - y_score is between 0 and 1
         - every row_id exists in that split's file and y_true matches its label
         - ULB files are checked against TRAIN/VAL/TEST_FILE, files starting with "paysim_"
           against the PAYSIM_* files
    4. check_paysim(): config.PAYSIM_TRAIN_FILE, PAYSIM_VAL_FILE, PAYSIM_TEST_FILE
         - row and fraud counts match EXPECTED_PAYSIM
         - nameOrig, nameDest, isFlaggedFraud are absent; no text columns are left
         - no row_id appears in more than one split
    5. main(): run every check whose files exist, print PASS / FAIL / SKIPPED per check,
       and exit with code 1 if anything failed.

DO NOT
    - change or rewrite any file. Checks only read.
"""

import sys

from src import config

# (rows, fraud) per split, from the class counts Vaibhav posted for the 60/20/20 split
EXPECTED_ULB = {"train": (170_883, 295), "val": (56_962, 99), "test": (56_962, 98)}
EXPECTED_PAYSIM = {"train": (600_000, 775), "val": (200_000, 258), "test": (200_000, 258)}


def check_processed() -> None:
    # TODO (Kanishq)
    raise NotImplementedError


def check_balanced() -> None:
    # TODO (Kanishq)
    raise NotImplementedError


def check_predictions(split: str) -> None:
    # TODO (Kanishq)
    raise NotImplementedError


def check_paysim() -> None:
    # TODO (Kanishq)
    raise NotImplementedError


def main() -> None:
    # TODO (Kanishq): run each check, skip ones whose files don't exist yet, summarize
    check_processed()
    check_balanced()
    check_predictions("val")
    check_predictions("test")
    check_paysim()
    sys.exit(0)


if __name__ == "__main__":
    main()
