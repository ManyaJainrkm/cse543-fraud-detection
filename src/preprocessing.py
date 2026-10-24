"""
MODULE 1: Data & Preprocessing
OWNER: Vaibhav
RUN:   python -m src.preprocessing
RUNS FIRST: every other module depends on your output. Target: mid-week.

GOAL
    Turn data/creditcard.csv into ONE fixed train / validation / test split that everyone loads.
    Fixes the reference repo's broken preprocessing.

WHAT YOU NEED TO IMPLEMENT
    1. load_raw():   read config.RAW_CSV, check shape (284,807 x 31) and that config.TARGET exists.
    2. split():      stratified split on `Class` using config.RANDOM_STATE:
                     test = config.TEST_SIZE of all data; validation = config.VAL_SIZE of the remainder.
                     Keep the original row index as a `row_id` column (evaluation joins on it).
    3. scale():      scale `Time` and `Amount` (config.COLS_TO_SCALE). V1-V28 are already PCA'd.
                     Fit the scaler on TRAIN ONLY, then transform val and test with it.
                     Fitting on the full dataset leaks test information.
    4. save():       write config.TRAIN_FILE, VAL_FILE, TEST_FILE (parquet) and save the
                     fitted scaler to config.MODELS_DIR (joblib).
    5. Print class counts per split so the team can sanity-check (~0.17% fraud in each).

NOTE FOR SWATI (BiLSTM): she may need rows in `Time` order to build sequences.
    Keep `row_id` and the raw `Time` value (e.g. as `Time_raw`) so she can re-sort.

DO NOT
    - resample / balance anything here (that's Siddarthan's module)
    - touch the test set beyond transforming it
"""

import pandas as pd

from src import config


def load_raw() -> pd.DataFrame:
    # TODO (Vaibhav)
    raise NotImplementedError


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # TODO (Vaibhav): return train, val, test
    raise NotImplementedError


def scale(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame):
    # TODO (Vaibhav): fit on train only; return scaled train, val, test and the fitted scaler
    raise NotImplementedError


def save(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame, scaler) -> None:
    # TODO (Vaibhav)
    raise NotImplementedError


def main() -> None:
    df = load_raw()
    train, val, test = split(df)
    train, val, test, scaler = scale(train, val, test)
    save(train, val, test, scaler)


if __name__ == "__main__":
    main()
