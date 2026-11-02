"""
MODULE 1B: PaySim Data & Preprocessing

OWNER: Vaibhav

RUN:
    python -m src.paysim_preprocessing

GOAL:
    Prepare the PaySim digital-wallet dataset for the focused LightGBM
    experiment using the same leakage-free 60/20/20 methodology as ULB.

STEPS:
    1. Load data/paysim.csv.
    2. Take a reproducible stratified sample of 1,000,000 transactions.
    3. Preserve the original row index as row_id.
    4. Drop account identifiers nameOrig and nameDest.
    5. Drop isFlaggedFraud to prevent leakage from the old rule-based flag.
    6. One-hot encode transaction type.
    7. Create one fixed stratified 60/20/20 train/validation/test split.
    8. Fit numeric scaling on training data only.
    9. Save all three processed splits as Parquet files.

DO NOT:
    - Resample or balance the dataset here.
    - Fit preprocessing using validation or test data.
    - Use the test set for tuning.
"""

import pandas as pd
import joblib

from src import config
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_raw() -> pd.DataFrame:
    """Load and validate the raw PaySim digital-wallet dataset."""

    if not config.PAYSIM_CSV.exists():
        raise FileNotFoundError(
            f"Dataset not found at {config.PAYSIM_CSV}. "
            "Download the PaySim dataset and save it as data/paysim.csv."
        )

    df = pd.read_csv(config.PAYSIM_CSV)

    expected_columns = [
        "step",
        "type",
        "amount",
        "nameOrig",
        "oldbalanceOrg",
        "newbalanceOrig",
        "nameDest",
        "oldbalanceDest",
        "newbalanceDest",
        "isFraud",
        "isFlaggedFraud",
    ]

    missing_columns = [
        column for column in expected_columns if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"PaySim dataset is missing required columns: {missing_columns}"
        )

    if len(df) != 6_362_620:
        raise ValueError(
            f"Unexpected PaySim row count: {len(df):,}. "
            "Expected 6,362,620 rows."
        )

    print(
        f"Loaded PaySim dataset: {df.shape[0]:,} rows, "
        f"{df.shape[1]} columns"
    )

    return df


def sample_data(df: pd.DataFrame) -> pd.DataFrame:
    """Take a reproducible 1M-row sample stratified by the fraud label."""

    sample, _ = train_test_split(
        df,
        train_size=1_000_000,
        random_state=config.RANDOM_STATE,
        stratify=df["isFraud"],
    )

    sample = sample.copy()

    # Preserve each transaction's original PaySim row index.
    sample["row_id"] = sample.index

    print(
        f"PaySim sample: {len(sample):,} transactions | "
        f"{int(sample['isFraud'].sum()):,} fraud | "
        f"{sample['isFraud'].mean() * 100:.4f}% fraud"
    )

    return sample


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Remove leakage/identifier columns and one-hot encode transaction type."""

    df = df.copy()

    columns_to_drop = [
        "nameOrig",
        "nameDest",
        "isFlaggedFraud",
    ]

    df = df.drop(columns=columns_to_drop)

    # Convert the categorical transaction type into numeric indicator columns.
    df = pd.get_dummies(
        df,
        columns=["type"],
        prefix="type",
        dtype=int,
    )

    print(
        "Dropped columns: "
        "nameOrig, nameDest, isFlaggedFraud"
    )

    type_columns = sorted(
        column for column in df.columns if column.startswith("type_")
    )

    print(f"One-hot encoded type columns: {type_columns}")

    return df


def split(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create a reproducible stratified 60/20/20 split."""

    train_val, test = train_test_split(
        df,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=df["isFraud"],
    )

    train, val = train_test_split(
        train_val,
        test_size=config.VAL_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=train_val["isFraud"],
    )

    return train.copy(), val.copy(), test.copy()


def scale(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
):
    """Scale PaySim numeric features using training data only."""

    train = train.copy()
    val = val.copy()
    test = test.copy()

    scaler = StandardScaler()

    train[config.PAYSIM_COLS_TO_SCALE] = scaler.fit_transform(
        train[config.PAYSIM_COLS_TO_SCALE]
    )

    val[config.PAYSIM_COLS_TO_SCALE] = scaler.transform(
        val[config.PAYSIM_COLS_TO_SCALE]
    )

    test[config.PAYSIM_COLS_TO_SCALE] = scaler.transform(
        test[config.PAYSIM_COLS_TO_SCALE]
    )

    return train, val, test, scaler


def save(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    scaler,
) -> None:
    """Save processed PaySim splits and the fitted scaler."""

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)

    train.to_parquet(config.PAYSIM_TRAIN_FILE, index=False)
    val.to_parquet(config.PAYSIM_VAL_FILE, index=False)
    test.to_parquet(config.PAYSIM_TEST_FILE, index=False)

    scaler_path = config.MODELS_DIR / "paysim_scaler.joblib"
    joblib.dump(scaler, scaler_path)

    print(f"Saved PaySim train split:      {config.PAYSIM_TRAIN_FILE}")
    print(f"Saved PaySim validation split: {config.PAYSIM_VAL_FILE}")
    print(f"Saved PaySim test split:       {config.PAYSIM_TEST_FILE}")
    print(f"Saved PaySim scaler:           {scaler_path}")


def print_split_summary(name: str, df: pd.DataFrame) -> None:
    """Print transaction and fraud counts for a PaySim split."""

    total = len(df)
    fraud = int(df["isFraud"].sum())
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
    df = sample_data(df)
    df = clean(df)

    train, val, test = split(df)
    train, val, test, scaler = scale(train, val, test)

    print("\nPaySim split summary:")
    print_split_summary("Train", train)
    print_split_summary("Validation", val)
    print_split_summary("Test", test)

    save(train, val, test, scaler)


if __name__ == "__main__":
    main()
