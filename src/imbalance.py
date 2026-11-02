"""
MODULE 2: Class Imbalance Handling
OWNER: Siddarthan
RUN:   python -m src.imbalance
RUNS SECOND: needs Vaibhav's config.TRAIN_FILE. Target: mid-week.

GOAL
    Only ~0.17% of transactions are fraud; the reference repo ignored this completely.
    Produce balanced TRAINING sets and compare which strategy works best.

WHAT YOU NEED TO IMPLEMENT
    1. Load config.TRAIN_FILE.
    2. One output per strategy in config.IMBALANCE_STRATEGIES, saved to
       config.balanced_train_file(strategy):
         - "none":         unchanged train set (the baseline every other strategy is compared to)
         - "smote":        imblearn.over_sampling.SMOTE(random_state=config.RANDOM_STATE)
         - "undersample":  imblearn.under_sampling.RandomUnderSampler(random_state=config.RANDOM_STATE)
         - "class_weight": no resampling. Compute weights (e.g. sklearn.utils.class_weight
                           .compute_class_weight("balanced", ...)) and save them to
                           config.CLASS_WEIGHTS_FILE for Tejas and Swati to use.
    3. Exclude `row_id` (and `Time_raw` if present) from the features you resample;
       SMOTE rows are synthetic and have no real row_id.
    4. Short comparison: a quick model (e.g. logistic regression) per strategy, scored on
       config.VAL_FILE with PR-AUC and recall. Save to results/metrics/imbalance_comparison.csv.
    5. Upload the balanced files and class_weights.json to the shared Drive's processed folder
       (see "How files reach each other" in PLAN.md).

GOLDEN RULE
    Resample the TRAINING set only. Never the validation or test set.

HEADS-UP FOR SWATI
    SMOTE / undersampling output is unordered tabular rows, so it can't be turned into
    time-ordered sequences. For the BiLSTM, class_weight is the strategy that fits.
"""

from src import config


def load_train():
    # TODO (Siddarthan)
    raise NotImplementedError


def apply_strategy(train, strategy: str):
    # TODO (Siddarthan): return the resampled train set (or class weights for "class_weight")
    raise NotImplementedError


def compare_strategies() -> None:
    # TODO (Siddarthan): quick baseline per strategy, evaluated on the VALIDATION set only
    raise NotImplementedError


def main() -> None:
    train = load_train()
    for strategy in config.IMBALANCE_STRATEGIES:
        apply_strategy(train, strategy)
    compare_strategies()


if __name__ == "__main__":
    main()
