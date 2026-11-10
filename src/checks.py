"""
MODULE 7: Pipeline Checks
OWNER: Kanishq
RUN:   python -m src.checks
RUNS ANY TIME: checks whichever shared files exist so far and skips the rest.

GOAL
    Catch broken handoffs before they spread. Seven people pass files to each other, and one
    wrong column or overlapping split would silently invalidate everyone's results downstream.
    This is our version of tests: run it before opening a PR, and after downloading from Drive.

WHAT IT CHECKS
    1. check_processed(): config.TRAIN_FILE, VAL_FILE, TEST_FILE
         - row and fraud counts match EXPECTED_ULB (the counts Vaibhav posted)
         - columns: Time, V1-V28, Amount, Class, row_id, Time_raw; no missing values
         - no row_id appears twice, within a split or across splits
    2. check_balanced(): config.balanced_train_file(strategy) and config.CLASS_WEIGHTS_FILE
         - "smote" and "undersample" have only feature columns + Class (no row_id, no Time_raw),
           and both classes are the same size
         - "none" is identical to config.TRAIN_FILE
         - class_weights.json has "class_weight" and "scale_pos_weight", matching the train counts
    3. check_predictions(split): every CSV for "test" and "val" (see config.predictions_file)
         - exactly config.PREDICTION_COLUMNS, no duplicate row_id, no missing values
         - y_score is between 0 and 1, y_true is 0 or 1
         - named <model>_<strategy>.csv; every test file has a validation twin
         - every row_id exists in that split's file and y_true matches its label
         - ULB files are checked against TRAIN/VAL/TEST_FILE, files starting with "paysim_"
           against the PAYSIM_* files (skipped with a note if those aren't downloaded)
    4. check_paysim(): config.PAYSIM_TRAIN_FILE, PAYSIM_VAL_FILE, PAYSIM_TEST_FILE
         - row and fraud counts match EXPECTED_PAYSIM
         - nameOrig, nameDest, isFlaggedFraud are absent; no text columns are left
         - the three splits have the same columns; no row_id appears in more than one split
    5. main(): runs every check whose files exist, prints PASS / FAIL / SKIPPED per check,
       and exits with code 1 if anything failed.

DO NOT
    - change or rewrite any file. Checks only read.
"""

import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from src import config

# (rows, fraud) per split, from the class counts Vaibhav posted for the 60/20/20 split
EXPECTED_ULB = {"train": (170_883, 295), "val": (56_962, 99), "test": (56_962, 98)}
EXPECTED_PAYSIM = {"train": (600_000, 775), "val": (200_000, 258), "test": (200_000, 258)}

ULB_FEATURES = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount"]
ULB_COLUMNS = [*ULB_FEATURES, config.TARGET, "row_id", "Time_raw"]
PAYSIM_DROPPED = ["nameOrig", "nameDest", "isFlaggedFraud"]
PAYSIM_PREFIX = "paysim_"

ULB_FILES = {"train": config.TRAIN_FILE, "val": config.VAL_FILE, "test": config.TEST_FILE}
PAYSIM_FILES = {"train": config.PAYSIM_TRAIN_FILE, "val": config.PAYSIM_VAL_FILE, "test": config.PAYSIM_TEST_FILE}


class CheckFailed(Exception):
    """One or more problems were found. The message lists all of them."""


class Skipped(Exception):
    """The files this check needs aren't there yet."""


class Report:
    """Collects problems and notes so one run reports every problem, not just the first."""

    def __init__(self) -> None:
        self.problems: list[str] = []
        self.notes: list[str] = []

    def problem(self, message: str) -> None:
        self.problems.append(message)

    def note(self, message: str) -> None:
        self.notes.append(message)

    def finish(self) -> list[str]:
        if self.problems:
            raise CheckFailed("\n".join(self.problems))
        return self.notes


@lru_cache(maxsize=None)
def _read_parquet(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path)


def _rel(path: Path) -> str:
    try:
        return path.relative_to(config.ROOT).as_posix()
    except ValueError:
        return str(path)


def _require(paths) -> None:
    missing = [_rel(p) for p in paths if not p.exists()]
    if missing:
        raise Skipped("not found: " + ", ".join(missing))


def _check_columns(report: Report, name: str, frame: pd.DataFrame, expected: list[str]) -> None:
    missing = [c for c in expected if c not in frame.columns]
    extra = [c for c in frame.columns if c not in expected]
    if missing:
        report.problem(f"{name}: missing columns {missing}")
    if extra:
        report.problem(f"{name}: unexpected columns {extra}")


def _check_counts(report: Report, name: str, frame: pd.DataFrame, target: str, expected: tuple[int, int]) -> None:
    rows, fraud = len(frame), int(frame[target].sum())
    if (rows, fraud) != expected:
        report.problem(f"{name}: {rows:,} rows / {fraud:,} fraud, expected {expected[0]:,} / {expected[1]:,}")


def _check_labels(report: Report, name: str, labels: pd.Series) -> None:
    bad = ~labels.isin([0, 1])
    if bad.any():
        report.problem(f"{name}: {int(bad.sum()):,} labels are not 0 or 1")


def _check_row_ids(report: Report, splits: dict[str, pd.DataFrame], group: str) -> None:
    seen: dict[str, set] = {}
    for split, frame in splits.items():
        duplicated = int(frame["row_id"].duplicated().sum())
        if duplicated:
            report.problem(f"{group} {split}: {duplicated:,} duplicate row_id values")
        seen[split] = set(frame["row_id"])
    names = list(seen)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            overlap = seen[a] & seen[b]
            if overlap:
                report.problem(f"{group}: {len(overlap):,} row_ids appear in both {a} and {b}")


# ---------------------------------------------------------------------------------------------
# 1. Processed ULB splits (Vaibhav)
# ---------------------------------------------------------------------------------------------

def check_processed() -> list[str]:
    _require(ULB_FILES.values())
    report = Report()
    splits = {split: _read_parquet(path) for split, path in ULB_FILES.items()}
    for split, frame in splits.items():
        name = f"ulb {split}"
        _check_columns(report, name, frame, ULB_COLUMNS)
        if config.TARGET not in frame.columns or "row_id" not in frame.columns:
            continue
        _check_counts(report, name, frame, config.TARGET, EXPECTED_ULB[split])
        _check_labels(report, name, frame[config.TARGET])
        empty = int(frame.isna().sum().sum())
        if empty:
            report.problem(f"{name}: {empty:,} missing values")
    if all("row_id" in frame.columns for frame in splits.values()):
        _check_row_ids(report, splits, "ulb")
    total = sum(len(frame) for frame in splits.values())
    report.note(f"{total:,} rows in train/val/test, counts match what Vaibhav posted, no shared row_ids")
    return report.finish()


# ---------------------------------------------------------------------------------------------
# 2. Balanced training sets and class weights (Siddarthan)
# ---------------------------------------------------------------------------------------------

def check_balanced() -> list[str]:
    resampled = [s for s in config.IMBALANCE_STRATEGIES if s != "class_weight"]
    files = [config.balanced_train_file(s) for s in resampled] + [config.CLASS_WEIGHTS_FILE]
    if not any(path.exists() for path in files):
        _require(files)
    report = Report()
    for path in files:
        if not path.exists():
            report.problem(f"{_rel(path)} not found (the other imbalance files are there)")

    train_rows, train_fraud = EXPECTED_ULB["train"]
    train_legit = train_rows - train_fraud

    none_file = config.balanced_train_file("none")
    if none_file.exists():
        if not config.TRAIN_FILE.exists():
            report.problem(f"can't compare {_rel(none_file)}: {_rel(config.TRAIN_FILE)} not found")
        else:
            try:
                pd.testing.assert_frame_equal(_read_parquet(none_file), _read_parquet(config.TRAIN_FILE))
            except AssertionError as error:
                first_line = str(error).strip().splitlines()[0]
                report.problem(f"train_none is not identical to train.parquet ({first_line})")

    expected_sizes = {"smote": train_legit, "undersample": train_fraud}
    for strategy, per_class in expected_sizes.items():
        path = config.balanced_train_file(strategy)
        if not path.exists():
            continue
        frame = _read_parquet(path)
        name = f"train_{strategy}"
        _check_columns(report, name, frame, [*ULB_FEATURES, config.TARGET])
        if config.TARGET not in frame.columns:
            continue
        _check_labels(report, name, frame[config.TARGET])
        fraud = int((frame[config.TARGET] == 1).sum())
        legit = int((frame[config.TARGET] == 0).sum())
        if (legit, fraud) != (per_class, per_class):
            report.problem(f"{name}: {legit:,} legit / {fraud:,} fraud, expected {per_class:,} of each "
                           f"(balanced from {train_legit:,} legit / {train_fraud:,} fraud in train)")
        empty = int(frame.isna().sum().sum())
        if empty:
            report.problem(f"{name}: {empty:,} missing values")

    if config.CLASS_WEIGHTS_FILE.exists():
        try:
            weights = json.loads(config.CLASS_WEIGHTS_FILE.read_text())
        except json.JSONDecodeError as error:
            report.problem(f"class_weights.json is not valid JSON: {error}")
            weights = {}
        for key in ("class_weight", "scale_pos_weight"):
            if key not in weights:
                report.problem(f"class_weights.json: no {key!r} key")
        class_weight = weights.get("class_weight", {})
        if "class_weight" in weights and set(class_weight) != {"0", "1"}:
            report.problem(f"class_weights.json: class_weight keys are {sorted(class_weight)}, expected '0' and '1'")
        if "scale_pos_weight" in weights:
            expected_spw = train_legit / train_fraud
            if not np.isclose(float(weights["scale_pos_weight"]), expected_spw, rtol=1e-6):
                report.problem(f"class_weights.json: scale_pos_weight {weights['scale_pos_weight']}, "
                               f"expected {expected_spw:.4f} (legit / fraud in train)")

    report.note("train_none = train.parquet; smote and undersample are balanced and feature-only; "
                "class weights match train")
    return report.finish()


# ---------------------------------------------------------------------------------------------
# 3. Predictions files (Tejas, Swati, Kanishq for PaySim)
# ---------------------------------------------------------------------------------------------

def _labels_for(split: str, paysim: bool) -> pd.Series | None:
    """row_id -> true label from the processed split, or None if that file isn't downloaded."""
    path = (PAYSIM_FILES if paysim else ULB_FILES)[split]
    if not path.exists():
        return None
    target = config.PAYSIM_TARGET if paysim else config.TARGET
    frame = _read_parquet(path)
    return frame.set_index("row_id")[target]


def check_predictions(split: str) -> list[str]:
    folder = config.PREDICTIONS_DIR if split == "test" else config.VAL_PREDICTIONS_DIR
    paths = sorted(folder.glob("*.csv"))
    if not paths:
        raise Skipped(f"no predictions in {_rel(folder)}")
    report = Report()
    unchecked = set()
    for path in paths:
        name = f"{split}/{path.name}"
        paysim = path.stem.startswith(PAYSIM_PREFIX)

        if not any(path.stem.endswith(f"_{s}") for s in config.IMBALANCE_STRATEGIES):
            report.problem(f"{name}: name should be <model>_<strategy>.csv with a strategy from "
                           f"{config.IMBALANCE_STRATEGIES}")
        if split == "test":
            twin = config.VAL_PREDICTIONS_DIR / path.name
            if not twin.exists():
                report.problem(f"{name}: no validation twin at {_rel(twin)} (evaluation needs it)")

        frame = pd.read_csv(path)
        if list(frame.columns) != config.PREDICTION_COLUMNS:
            report.problem(f"{name}: columns {list(frame.columns)}, expected exactly {config.PREDICTION_COLUMNS}")
            continue
        if frame.empty:
            report.problem(f"{name}: no rows")
            continue
        empty = int(frame.isna().sum().sum())
        if empty:
            report.problem(f"{name}: {empty:,} missing values")
            continue
        duplicated = int(frame["row_id"].duplicated().sum())
        if duplicated:
            report.problem(f"{name}: {duplicated:,} duplicate row_id values")
        _check_labels(report, name, frame["y_true"])
        out_of_range = int(((frame["y_score"] < 0) | (frame["y_score"] > 1)).sum())
        if out_of_range:
            report.problem(f"{name}: {out_of_range:,} y_score values outside [0, 1]")

        labels = _labels_for(split, paysim)
        if labels is None:
            unchecked.add("PaySim" if paysim else "ULB")
            continue
        unknown = ~frame["row_id"].isin(labels.index)
        if unknown.any():
            report.problem(f"{name}: {int(unknown.sum()):,} row_ids are not in the {split} split")
        known = frame.loc[~unknown]
        mismatched = int((known["y_true"].to_numpy() != labels.loc[known["row_id"]].to_numpy()).sum())
        if mismatched:
            report.problem(f"{name}: y_true disagrees with the {split} split's label on {mismatched:,} rows")

    report.note(f"{len(paths)} files: format OK, scores in [0, 1]")
    for group in sorted(unchecked):
        report.note(f"{group} {split} split not downloaded, so row_ids and labels weren't compared against it")
    return report.finish()


# ---------------------------------------------------------------------------------------------
# 4. Processed PaySim splits (Vaibhav)
# ---------------------------------------------------------------------------------------------

def check_paysim() -> list[str]:
    _require(PAYSIM_FILES.values())
    report = Report()
    splits = {split: _read_parquet(path) for split, path in PAYSIM_FILES.items()}
    reference = list(splits["train"].columns)
    for split, frame in splits.items():
        name = f"paysim {split}"
        if list(frame.columns) != reference:
            report.problem(f"{name}: columns differ from paysim train ({sorted(set(frame.columns) ^ set(reference))})")
        leaking = [c for c in PAYSIM_DROPPED if c in frame.columns]
        if leaking:
            report.problem(f"{name}: should have been dropped: {leaking}")
        text = [c for c in frame.columns
                if not (pd.api.types.is_numeric_dtype(frame[c]) or pd.api.types.is_bool_dtype(frame[c]))]
        if text:
            report.problem(f"{name}: text columns left (one-hot encode or drop them): {text}")
        for column in (config.PAYSIM_TARGET, "row_id"):
            if column not in frame.columns:
                report.problem(f"{name}: missing column {column!r}")
        if config.PAYSIM_TARGET not in frame.columns:
            continue
        _check_counts(report, name, frame, config.PAYSIM_TARGET, EXPECTED_PAYSIM[split])
        _check_labels(report, name, frame[config.PAYSIM_TARGET])
        empty = int(frame.isna().sum().sum())
        if empty:
            report.problem(f"{name}: {empty:,} missing values")
    if all("row_id" in frame.columns for frame in splits.values()):
        _check_row_ids(report, splits, "paysim")
    report.note("counts match, leaking and text columns gone, no shared row_ids")
    return report.finish()


# ---------------------------------------------------------------------------------------------

CHECKS = [
    ("processed ULB splits", check_processed, ()),
    ("balanced train sets + class weights", check_balanced, ()),
    ("validation predictions", check_predictions, ("val",)),
    ("test predictions", check_predictions, ("test",)),
    ("processed PaySim splits", check_paysim, ()),
]


def main() -> None:
    failed = 0
    for label, check, args in CHECKS:
        try:
            notes = check(*args)
        except Skipped as reason:
            print(f"SKIPPED  {label}: {reason}")
            continue
        except CheckFailed as problems:
            failed += 1
            print(f"FAIL     {label}")
            for line in str(problems).splitlines():
                print(f"           - {line}")
            continue
        except Exception as error:  # an unreadable file is a failed handoff too
            failed += 1
            print(f"FAIL     {label}: {type(error).__name__}: {error}")
            continue
        print(f"PASS     {label}")
        for line in notes:
            print(f"           {line}")

    print()
    if failed:
        print(f"{failed} check(s) failed. Fix them before opening a PR.")
        sys.exit(1)
    print("No failures.")
    sys.exit(0)


if __name__ == "__main__":
    main()
