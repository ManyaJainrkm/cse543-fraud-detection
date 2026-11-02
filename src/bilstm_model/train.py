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

from src import config


def build_model(input_shape):
    # TODO (Swati)
    raise NotImplementedError


def train_and_save() -> None:
    # TODO (Swati): train, early-stop on val, save model, write val and test predictions
    raise NotImplementedError


def main() -> None:
    train_and_save()


if __name__ == "__main__":
    main()
