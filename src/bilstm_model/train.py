"""
MODULE 4b: BiLSTM Model
OWNER: Swati
RUN:   python -m src.bilstm_model.train
RUNS THIRD: needs Vaibhav's split and Ishansh's windows. Hardest build, so start on a first version now.

GOAL
    A BiLSTM that models transaction SEQUENCES meaningfully, not the reference repo's trick of
    reshaping one transaction into a length-1 "sequence" (which makes the LSTM pointless).
    Save the trained model and write predictions in the shared format.

WHO BUILDS WHAT
    - Ishansh builds the windows and chooses k in src/bilstm_model/sequences.py. Don't rebuild them here.
      Import build_sequences() from there and agree on the input shape early: (n_windows, k + 1, n_features).
    - Imbalance: SMOTE rows can't be placed in a time sequence, so the BiLSTM uses "class_weight" only
      (pass class_weight=... to model.fit, using config.CLASS_WEIGHTS_FILE).

WHAT YOU NEED TO IMPLEMENT
    1. build_model(): keras.Input -> keras.layers.Bidirectional(keras.layers.LSTM(...)) -> Dense(1, sigmoid).
       Use `import keras` (Keras 3, installed with TensorFlow 2.21).
       Ishansh's window-length study calls this function, so keep input_shape as its argument.
    2. Train with early stopping on the VALIDATION windows (keras.callbacks.EarlyStopping). Never the test set.
    3. Save to config.model_file(config.BILSTM, "class_weight", "keras")
       (Keras 3 native format; the old .h5 format is legacy).
    4. Write BOTH predictions files with config.PREDICTION_COLUMNS:
       config.predictions_file(config.BILSTM, "class_weight") for the test windows and
       config.predictions_file(config.BILSTM, "class_weight", "val") for the validation windows.
       row_id is the row_id of the last transaction in the window.

MAC NOTE
    TensorFlow 2.21 has no wheels for Intel Macs. If your Mac is Intel, run this module on Google Colab.
"""

import json
import sys

import pandas as pd

from src import config

LSTM_UNITS = 64
DROPOUT = 0.3
LEARNING_RATE = 1e-3
EPOCHS = 20
BATCH_SIZE = 256
PATIENCE = 3
DEFAULT_K = 10


def build_model(input_shape):
    """Bidirectional LSTM over a (k + 1, n_features) window, one fraud probability out."""
    import keras

    model = keras.Sequential([
        keras.Input(shape=input_shape),
        keras.layers.Bidirectional(keras.layers.LSTM(LSTM_UNITS)),
        keras.layers.Dropout(DROPOUT),
        keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="binary_crossentropy",
        metrics=[keras.metrics.AUC(curve="PR", name="pr_auc")],
    )
    return model


def _class_weights() -> dict:
    with open(config.CLASS_WEIGHTS_FILE) as f:
        weights = json.load(f)["class_weight"]
    return {int(label): float(weight) for label, weight in weights.items()}


def chosen_k() -> int:
    """k with the best validation PR-AUC in Ishansh's window-length study, else the default."""
    if config.WINDOW_STUDY_FILE.exists():
        study = pd.read_csv(config.WINDOW_STUDY_FILE)
        return int(study.loc[study["val_pr_auc"].idxmax(), "k"])
    return DEFAULT_K


def fit(sequences, k: int):
    """Train on the training windows, early-stop on the validation windows (never test)."""
    import keras

    X_train, y_train, _ = sequences["train"]
    X_val, y_val, _ = sequences["val"]
    keras.utils.set_random_seed(config.RANDOM_STATE)
    model = build_model((k + 1, X_train.shape[2]))
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=_class_weights(),
        callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE,
                                                 restore_best_weights=True)],
        verbose=2,
    )
    return model, history


def write_predictions(model, sequences) -> None:
    for split in ("val", "test"):
        X, y, row_ids = sequences[split]
        scores = model.predict(X, batch_size=1024, verbose=0).ravel()
        out = config.predictions_file(config.BILSTM, "class_weight", split)
        out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"row_id": row_ids, "y_true": y, "y_score": scores})[
            config.PREDICTION_COLUMNS].to_csv(out, index=False)
        print(f"Saved {split} predictions: {out}")


def train_and_save(k: int | None = None) -> None:
    from src.bilstm_model.sequences import build_sequences, load_all_splits

    k = chosen_k() if k is None else k
    sequences = build_sequences(load_all_splits(), k)
    model, _ = fit(sequences, k)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model.save(config.model_file(config.BILSTM, "class_weight", "keras"))
    write_predictions(model, sequences)


def main() -> None:
    train_and_save(int(sys.argv[1]) if len(sys.argv) > 1 else None)


if __name__ == "__main__":
    main()
