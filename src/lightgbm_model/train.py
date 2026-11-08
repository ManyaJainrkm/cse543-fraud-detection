"""
LightGBM fraud model (Tejas).

Trains one LightGBM per imbalance strategy, tunes and early-stops on validation PR-AUC,
saves each model to saved_models/ and writes val and test predictions to results/predictions/.

Run from the repo root:
    python -m src.lightgbm_model.train                    ULB, all four strategies
    python -m src.lightgbm_model.train --dataset paysim   PaySim, class_weight only
"""

import argparse
import itertools
import json

import joblib
import lightgbm
import pandas as pd
from sklearn.metrics import average_precision_score

from src import config

PARAMETER_GRID = {
    "num_leaves": [15, 31, 63],
    "learning_rate": [0.03, 0.1],
    "min_child_samples": [20, 100],
}
MAX_TREES = 2000
EARLY_STOPPING_ROUNDS = 100
DROP_COLUMNS = ["row_id", "Time_raw"]


def dataset_files(dataset: str, strategy: str):
    if dataset == "paysim":
        return config.PAYSIM_TRAIN_FILE, config.PAYSIM_VAL_FILE, config.PAYSIM_TEST_FILE, config.PAYSIM_TARGET
    if strategy == "class_weight":
        train_file = config.TRAIN_FILE
    else:
        train_file = config.balanced_train_file(strategy)
    return train_file, config.VAL_FILE, config.TEST_FILE, config.TARGET


def row_ids(frame: pd.DataFrame) -> pd.Series:
    if "row_id" in frame.columns:
        return frame["row_id"].reset_index(drop=True)
    return pd.Series(frame.index, name="row_id")


def features_and_target(frame: pd.DataFrame, target: str, feature_columns=None):
    features = frame.drop(columns=[target, *DROP_COLUMNS], errors="ignore")
    if feature_columns is not None:
        features = features[feature_columns]
    bool_columns = features.select_dtypes(include="bool").columns
    features[bool_columns] = features[bool_columns].astype(int)
    return features, frame[target].astype(int)


def load_data(dataset: str, strategy: str):
    train_file, val_file, test_file, target = dataset_files(dataset, strategy)
    train_frame = pd.read_parquet(train_file)
    val_frame = pd.read_parquet(val_file)
    test_frame = pd.read_parquet(test_file)

    X_train, y_train = features_and_target(train_frame, target)
    feature_columns = list(X_train.columns)
    X_val, y_val = features_and_target(val_frame, target, feature_columns)
    X_test, y_test = features_and_target(test_frame, target, feature_columns)

    return X_train, y_train, X_val, y_val, X_test, y_test, row_ids(val_frame), row_ids(test_frame)


def positive_class_weight(dataset: str, y_train: pd.Series) -> float:
    if dataset == "paysim":
        return float((y_train == 0).sum() / (y_train == 1).sum())
    with open(config.CLASS_WEIGHTS_FILE) as weights_file:
        return float(json.load(weights_file)["scale_pos_weight"])


def fit_model(parameters, X_train, y_train, X_val, y_val):
    model = lightgbm.LGBMClassifier(
        n_estimators=MAX_TREES,
        metric="average_precision",
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=config.RANDOM_STATE,
        verbosity=-1,
        **parameters,
    )
    model.fit(
        X_train,
        y_train,
        eval_X=(X_val,),
        eval_y=(y_val,),
        callbacks=[lightgbm.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
    )
    return model


def train(dataset: str, strategy: str):
    X_train, y_train, X_val, y_val, *_ = load_data(dataset, strategy)

    fixed_parameters = {}
    if strategy == "class_weight":
        fixed_parameters["scale_pos_weight"] = positive_class_weight(dataset, y_train)
        fixed_parameters["max_delta_step"] = 1.0

    best_model, best_score, best_parameters = None, -1.0, None
    grid_names = list(PARAMETER_GRID)
    for values in itertools.product(*PARAMETER_GRID.values()):
        parameters = {**dict(zip(grid_names, values)), **fixed_parameters}
        model = fit_model(parameters, X_train, y_train, X_val, y_val)
        val_score = average_precision_score(y_val, model.predict_proba(X_val)[:, 1])
        if val_score > best_score:
            best_model, best_score, best_parameters = model, val_score, parameters

    print(
        f"{dataset} {strategy}: val PR-AUC {best_score:.4f}, "
        f"trees {best_model.best_iteration_}, params {best_parameters}"
    )
    return best_model


def save_model_and_predictions(model, dataset: str, strategy: str) -> None:
    model_name = config.PAYSIM_LIGHTGBM if dataset == "paysim" else config.LIGHTGBM
    _, _, X_val, y_val, X_test, y_test, val_row_ids, test_row_ids = load_data(dataset, strategy)

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, config.model_file(model_name, strategy))

    for split, X, y, ids in [("val", X_val, y_val, val_row_ids), ("test", X_test, y_test, test_row_ids)]:
        output_file = config.predictions_file(model_name, strategy, split)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        predictions = pd.DataFrame({
            "row_id": ids.to_numpy(),
            "y_true": y.to_numpy(),
            "y_score": model.predict_proba(X)[:, 1],
        })
        predictions[config.PREDICTION_COLUMNS].to_csv(output_file, index=False)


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
