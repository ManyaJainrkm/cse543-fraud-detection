"""
MODULE 4a: BiLSTM Sequence Pipeline (Time Series)
OWNER: Ishansh
RUN:   python -m src.bilstm_model.sequences
RUNS THIRD: needs Vaibhav's split. Can start now on the raw data sorted by time.

GOAL
    Build the time-ordered windows Swati's BiLSTM trains on, and choose the window length k.
    This replaces the reference repo's length-1 "sequences."

WHAT YOU NEED TO IMPLEMENT
    1. load_all_splits(): load config.TRAIN_FILE, VAL_FILE, and TEST_FILE, label each row with its
       split, and sort all rows by `Time_raw`, using `row_id` to break ties so the order is repeatable.
    2. build_sequences(): for each transaction, a window of the previous k transactions + itself,
       shape (k+1, n_features). The window's label is the label of its LAST transaction.
       The window must END at the transaction being classified (past context only).
       Rows too early to have k previous transactions get no window.
    3. Assign each window to train / val / test by its LAST transaction's split.
    4. window_length_study(): train with each k in config.WINDOW_LENGTHS using Swati's build_model(),
       score on the VALIDATION windows with PR-AUC, and save the table to config.WINDOW_STUDY_FILE.
       Put the chosen k in the group chat so Swati can use it.

FEATURES
    Drop `row_id`, `Time_raw`, and `Class` from the window features. Keep the scaled `Time`.
    Return row_ids separately so predictions can be written against them.

KNOWN LIMITATION (say this in the report)
    The split is random, so a window can contain transactions from other splits as past context.
    Only their features are used, never their labels. See PLAN.md §3.

COORDINATE WITH SWATI
    Agree on the input shape early: (n_windows, k + 1, n_features).
"""

from src import config


def load_all_splits():
    # TODO (Ishansh): return one DataFrame sorted by Time_raw, with a `split` column
    raise NotImplementedError


def build_sequences(df, window: int):
    # TODO (Ishansh): return {"train": (X, y, row_ids), "val": (...), "test": (...)}
    # X has shape (n, window + 1, n_features)
    raise NotImplementedError


def window_length_study() -> None:
    # TODO (Ishansh): compare config.WINDOW_LENGTHS on validation, write config.WINDOW_STUDY_FILE
    raise NotImplementedError


def main() -> None:
    window_length_study()


if __name__ == "__main__":
    main()
