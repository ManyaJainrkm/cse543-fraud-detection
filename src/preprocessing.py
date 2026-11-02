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

NOTE FOR ISHANSH (BiLSTM windows): sequences need rows in `Time` order.
    Keep `row_id` and the raw `Time` value (e.g. as `Time_raw`) so the rows can be re-sorted.

DO NOT
    - resample / balance anything here (that's Siddarthan's module)
    - touch the test set beyond transforming it
"""

import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from src import config


def load_raw() -> pd.DataFrame:
    """Load and validate the raw ULB credit card fraud dataset."""

    if not config.RAW_CSV.exists():
        raise FileNotFoundError(
            f"Dataset not found at {config.RAW_CSV}. "
            "Download creditcard.csv and place it in the data/ directory."
        )

    df = pd.read_csv(config.RAW_CSV)

    expected_shape = (284_807, 31)
    if df.shape != expected_shape:
        raise ValueError(
            f"Unexpected dataset shape: {df.shape}. "
            f"Expected {expected_shape}."
        )

    if config.TARGET not in df.columns:
        raise ValueError(
            f"Target column '{config.TARGET}' not found in dataset."
        )

    print(f"Loaded dataset: {df.shape[0]:,} rows, {df.shape[1]} columns")

    return df


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create one reproducible stratified train/validation/test split."""

    df = df.copy()

    # Preserve the original dataset row index for downstream evaluation.
    df["row_id"] = df.index

    # Preserve raw Time for sequence construction before Time is scaled.
    df["Time_raw"] = df["Time"]

    # First split: hold out the final test set.
    train_val, test = train_test_split(
        df,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=df[config.TARGET],
    )

    # Second split: create validation data from the remaining training data.
    train, val = train_test_split(
        train_val,
        test_size=config.VAL_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=train_val[config.TARGET],
    )

    # Copy to avoid chained-assignment issues in later preprocessing.
    train = train.copy()
    val = val.copy()
    test = test.copy()

    return train, val, test


def scale(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
):
    """Scale Time and Amount using statistics learned from training data only."""

    train = train.copy()
    val = val.copy()
    test = test.copy()

    scaler = StandardScaler()

    # Learn scaling parameters exclusively from training data.
    train[config.COLS_TO_SCALE] = scaler.fit_transform(
        train[config.COLS_TO_SCALE]
    )

    # Apply the same training-derived transformation to validation and test.
    val[config.COLS_TO_SCALE] = scaler.transform(
        val[config.COLS_TO_SCALE]
    )

    test[config.COLS_TO_SCALE] = scaler.transform(
        test[config.COLS_TO_SCALE]
    )

    return train, val, test, scaler


def save(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    scaler,
) -> None:
    """Save processed splits and the fitted Time/Amount scaler."""

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    train.to_parquet(config.TRAIN_FILE, index=False)
    val.to_parquet(config.VAL_FILE, index=False)
    test.to_parquet(config.TEST_FILE, index=False)

    scaler_path = config.MODELS_DIR / "time_amount_scaler.joblib"
    joblib.dump(scaler, scaler_path)

    print(f"Saved train split:      {config.TRAIN_FILE}")
    print(f"Saved validation split: {config.VAL_FILE}")
    print(f"Saved test split:       {config.TEST_FILE}")
    print(f"Saved scaler:           {scaler_path}")


def print_split_summary(name: str, df: pd.DataFrame) -> None:
    """Print transaction and fraud counts for a dataset split."""

    total = len(df)
    fraud = int(df[config.TARGET].sum())
    legitimate = total - fraud
    fraud_rate = (fraud / total) * 100

    print(
        f"{name}: {total:,} transactions | "
        f"{legitimate:,} legitimate | "
        f"{fraud:,} fraud | "
        f"{fraud_rate:.4f}% fraud"
    )


def main() -> None:
    df = load_raw()

    train, val, test = split(df)
    train, val, test, scaler = scale(train, val, test)

    print("\nSplit summary:")
    print_split_summary("Train", train)
    print_split_summary("Validation", val)
    print_split_summary("Test", test)

    save(train, val, test, scaler)


if __name__ == "__main__":
    main()
