"""
MODULE 3: LightGBM Model
OWNER: Tejas
RUN:   python -m src.lightgbm_model.train                    (ULB, every strategy)
       python -m src.lightgbm_model.train --dataset paysim   (PaySim, class_weight only; Kanishq runs this)
RUNS THIRD: needs Vaibhav's split and Siddarthan's balanced training sets.

GOAL
    Build, tune, and train LightGBM; SAVE the trained model (the reference repo never did);
    write predictions in the shared format so Manya can evaluate them.

WHAT YOU NEED TO IMPLEMENT
    1. ULB: for each strategy in config.IMBALANCE_STRATEGIES, load config.balanced_train_file(strategy).
       For "class_weight", train on the unchanged train set and pass the weights from
       config.CLASS_WEIGHTS_FILE (LGBMClassifier(class_weight=...) or scale_pos_weight).
    2. PaySim: load config.PAYSIM_TRAIN_FILE, PAYSIM_VAL_FILE, and PAYSIM_TEST_FILE; the target is
       config.PAYSIM_TARGET. Compute class weights from the PaySim train set. Don't use
       config.CLASS_WEIGHTS_FILE, because those weights are for ULB.
    3. Tune hyperparameters and use early stopping on the validation set. Never the test set.
       Suggested: lightgbm.LGBMClassifier with eval_set=[(X_val, y_val)] and
       callbacks=[lightgbm.early_stopping(...)].
    4. Save each trained model to config.model_file(model_name, strategy)
       (Rajguru loads these for SHAP).
    5. Write BOTH predictions files with exactly config.PREDICTION_COLUMNS: row_id, y_true, y_score.
       config.predictions_file(model_name, strategy) for the test set and
       config.predictions_file(model_name, strategy, "val") for the validation set.
       Manya needs the validation scores to choose the decision threshold.

    model_name is config.LIGHTGBM for ULB and config.PAYSIM_LIGHTGBM for PaySim, so a PaySim run
    never overwrites the ULB files.

FEATURES
    Drop `row_id`, `Time_raw` (if present), and the target column from X.
"""

import argparse

from src import config


def load_data(dataset: str, strategy: str):
    # TODO (Tejas): return X_train, y_train, X_val, y_val, X_test, y_test, val_row_ids, test_row_ids
    raise NotImplementedError


def train(dataset: str, strategy: str):
    # TODO (Tejas): tune on validation, return the fitted model
    raise NotImplementedError


def save_model_and_predictions(model, dataset: str, strategy: str) -> None:
    # TODO (Tejas): save the model and write the val and test predictions
    raise NotImplementedError


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["ulb", "paysim"], default="ulb")
    dataset = parser.parse_args().dataset

    strategies = config.IMBALANCE_STRATEGIES if dataset == "ulb" else ["class_weight"]
    for strategy in strategies:
        model = train(dataset, strategy)
        save_model_and_predictions(model, dataset, strategy)


if __name__ == "__main__":
    main()
