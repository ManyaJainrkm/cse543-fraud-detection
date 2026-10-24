"""
MODULE 3: LightGBM Model
OWNER: Tejas
RUN:   python -m src.lightgbm_model.train
RUNS THIRD: needs Vaibhav's split and Siddarthan's balanced training sets.

GOAL
    Build, tune, and train LightGBM; SAVE the trained model (the reference repo never did);
    write test-set predictions in the shared format so Manya can evaluate them.

WHAT YOU NEED TO IMPLEMENT
    1. For each strategy in config.IMBALANCE_STRATEGIES, load config.balanced_train_file(strategy).
       For "class_weight", train on the unchanged train set and pass the weights
       (LGBMClassifier(class_weight=...) or scale_pos_weight).
    2. Tune hyperparameters and use early stopping on config.VAL_FILE. Never the test set.
       Suggested: lightgbm.LGBMClassifier with eval_set=[(X_val, y_val)] and
       callbacks=[lightgbm.early_stopping(...)].
    3. Save each trained model to config.MODELS_DIR / f"lightgbm_{strategy}.joblib"
       (Rajguru loads these for SHAP).
    4. Predict probabilities on config.TEST_FILE and write config.predictions_file("lightgbm", strategy)
       with exactly config.PREDICTION_COLUMNS: row_id, y_true, y_score.

FEATURES
    Drop `row_id`, `Time_raw` (if present), and `Class` from X.
"""

from src import config


def load_data(strategy: str):
    # TODO (Tejas): return X_train, y_train, X_val, y_val, X_test, y_test, test_row_ids
    raise NotImplementedError


def train(strategy: str):
    # TODO (Tejas): tune on validation, return the fitted model
    raise NotImplementedError


def save_model_and_predictions(model, strategy: str) -> None:
    # TODO (Tejas)
    raise NotImplementedError


def main() -> None:
    for strategy in config.IMBALANCE_STRATEGIES:
        model = train(strategy)
        save_model_and_predictions(model, strategy)


if __name__ == "__main__":
    main()
