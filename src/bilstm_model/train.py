"""
MODULE 4: BiLSTM Model
OWNER: Swati
RUN:   python -m src.bilstm_model.train
RUNS THIRD: needs Vaibhav's split. Hardest build, so start designing the sequence approach now.

GOAL
    A BiLSTM that models transaction SEQUENCES meaningfully, not the reference repo's trick of
    reshaping one transaction into a length-1 "sequence" (which makes the LSTM pointless).
    Save the trained model and write test-set predictions in the shared format.

DESIGN DECISIONS TO MAKE (discuss with Manya before coding)
    - The ULB dataset has NO card / customer ID, so you can't build per-cardholder histories.
      Most practical option: sort all rows by raw `Time`, and for each transaction build a
      window of the previous k transactions + itself, shape (k+1, n_features). The label is the
      label of the LAST transaction in the window.
    - The window must END at the transaction being classified (only past context).
      Using later transactions would be information you wouldn't have in real time.
    - Assign each window to train/val/test by its last transaction's row_id, using Vaibhav's split.
    - Imbalance: SMOTE rows can't be placed in a time sequence, so use "class_weight"
      (pass class_weight=... to model.fit). Write predictions as strategy "class_weight".
    - Write up why you chose k; it's a good point for the report.

WHAT YOU NEED TO IMPLEMENT
    1. build_sequences(): windows as described above.
    2. build_model(): keras.Input -> keras.layers.Bidirectional(keras.layers.LSTM(...)) -> Dense(1, sigmoid).
       Use `import keras` (Keras 3, installed with TensorFlow 2.21).
    3. Train with early stopping on the VALIDATION windows (keras.callbacks.EarlyStopping). Never the test set.
    4. Save to config.MODELS_DIR / "bilstm_class_weight.keras"
       (Keras 3 native format; the old .h5 format is legacy).
    5. Write config.predictions_file("bilstm", "class_weight") with config.PREDICTION_COLUMNS:
       row_id (of the last transaction in the window), y_true, y_score.

MAC NOTE
    TensorFlow 2.21 has no wheels for Intel Macs. If your Mac is Intel, run this module on Google Colab.
"""

from src import config


def build_sequences(df, window: int):
    # TODO (Swati): return X of shape (n, window + 1, n_features), y, row_ids
    raise NotImplementedError


def build_model(input_shape):
    # TODO (Swati)
    raise NotImplementedError


def train_and_save() -> None:
    # TODO (Swati): train, early-stop on val, save model, write test predictions
    raise NotImplementedError


def main() -> None:
    train_and_save()


if __name__ == "__main__":
    main()
