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
import pandas as pd
import numpy as np
from src import config

def load_all_splits():
    """
    Load the training, validation, and test datasets.

    Combine all transactions and sort them by their original
    transaction time. Keep track of the original split.
    """

    # Load the processed datasets using the shared paths
    train_df = pd.read_parquet(config.TRAIN_FILE)
    val_df = pd.read_parquet(config.VAL_FILE)
    test_df = pd.read_parquet(config.TEST_FILE)

    # Record which dataset each transaction came from
    train_df["split"] = "train"
    val_df["split"] = "val"
    test_df["split"] = "test"

    # Combine all three datasets
    combined_df = pd.concat(
        [train_df, val_df, test_df],
        ignore_index=True
    )

    # Check that the columns needed for sorting exist
    required_columns = ["Time_raw", "row_id", "Class"]

    missing_columns = [
        col for col in required_columns
        if col not in combined_df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Sort chronologically, using row_id to break ties
    combined_df = combined_df.sort_values(
        by=["Time_raw", "row_id"],
        kind="stable"
    ).reset_index(drop=True)

    return combined_df





def build_sequences(df, window: int):
    """
    Build time-ordered sequences with zero-padding at the start.

    Each sequence contains the previous 'window'
    transactions plus the current transaction.

    Early transactions are padded with zeros so that
    every transaction receives a prediction window.
    """

    if window < 1:
        raise ValueError("Window length must be at least 1.")

    # Columns excluded from model input
    excluded_columns = [
        "row_id",
        "Time_raw",
        "Class",
        "split"
    ]

    # Select only the transaction features
    feature_columns = [
        col for col in df.columns
        if col not in excluded_columns
    ]

    features = df[feature_columns].to_numpy(
        dtype=np.float32
    )

    labels = df["Class"].to_numpy()
    row_ids = df["row_id"].to_numpy()
    splits = df["split"].to_numpy()

    # Add zero rows before the first transaction
    # This gives early transactions enough history
    padded_features = np.pad(
        features,
        pad_width=((window, 0), (0, 0)),
        mode="constant",
        constant_values=0
    )

    from numpy.lib.stride_tricks import sliding_window_view

    # Build overlapping windows from padded features
    all_windows = sliding_window_view(
        padded_features,
        window_shape=window + 1,
        axis=0
    )

    # Shape: (n_transactions, window + 1, n_features)
    all_windows = np.moveaxis(all_windows, -1, 1)

    # Every transaction now gets a window
    # Keep the label and row_id of its final transaction
    results = {}

    for split_name in ["train", "val", "test"]:
        mask = splits == split_name

        results[split_name] = (
            all_windows[mask],
            labels[mask],
            row_ids[mask]
        )

    return results





def window_length_study() -> None:
    """
    Compare different sequence lengths using validation PR-AUC.

    Uses Swati's build_model(input_shape) to create a BiLSTM
    for each candidate window length.
    """
    import json
    import gc

    import keras
    from sklearn.metrics import average_precision_score

    from src.bilstm_model.train import build_model

    # Check that Swati's model has been implemented
    import inspect
    model_source = inspect.getsource(build_model)

    if "raise NotImplementedError" in model_source:
        print(
            "Swati's build_model() is not implemented yet. "
            "Window-length study cannot run."
        )
        return

    # Load the chronological transaction dataset
    df = load_all_splits()

    # Load class weights for imbalanced fraud detection
    with open(config.CLASS_WEIGHTS_FILE, "r") as f:
        weights_data = json.load(f)

    print("Class weights loaded:", weights_data)

    
    # Convert JSON keys from strings to integers
    class_weights = {
        int(class_id): float(weight)
        for class_id, weight in weights_data["class_weight"].items()
    }

    print("BiLSTM class weights:", class_weights)

    study_results = []


    for k in config.WINDOW_LENGTHS:
        print(f"\nTraining BiLSTM with k = {k}")

        sequences = build_sequences(df, k)

        X_train, y_train, _ = sequences["train"]
        X_val, y_val, _ = sequences["val"]

        keras.utils.set_random_seed(config.RANDOM_STATE)

        model = build_model(
            input_shape=(k + 1, X_train.shape[2])
        )

        early_stopping = keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True
        )

        model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=20,
            batch_size=256,
            class_weight=class_weights,
            callbacks=[early_stopping],
            verbose=1
        )

        val_scores = model.predict(
            X_val,
            batch_size=256,
            verbose=0
        ).ravel()

        pr_auc = average_precision_score(
            y_val,
            val_scores
        )

        print(f"k = {k}, Validation PR-AUC = {pr_auc:.6f}")

        study_results.append({
            "k": k,
            "sequence_length": k + 1,
            "val_pr_auc": pr_auc
        })

        del model, sequences
        del X_train, X_val, y_train, y_val
        keras.backend.clear_session()
        gc.collect()

    results_df = pd.DataFrame(study_results)

    config.WINDOW_STUDY_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    results_df.to_csv(
        config.WINDOW_STUDY_FILE,
        index=False
    )

    best_row = results_df.loc[
        results_df["val_pr_auc"].idxmax()
    ]

    print("\nWindow-length comparison:")
    print(results_df.to_string(index=False))

    print(f"\nBest window length: k = {int(best_row['k'])}")
    print(f"Validation PR-AUC: {best_row['val_pr_auc']:.6f}")
    print(f"Results saved to: {config.WINDOW_STUDY_FILE}")



def main() -> None:
    window_length_study()


if __name__ == "__main__":
    main()
