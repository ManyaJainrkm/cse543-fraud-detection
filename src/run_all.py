"""
MODULE 8: Run the Whole Pipeline
OWNER: Kanishq
RUN:   python -m src.run_all
       python -m src.run_all --from src.lightgbm_model.train   (start partway through)
RUNS LAST: proves the end-to-end run our plan promises.

GOAL
    One command that runs every step in order, so anyone (and our report) can show the
    pipeline works from processed data to results.

WHAT YOU NEED TO IMPLEMENT
    1. Run each module in STEPS in order with `python -m <module>` (subprocess, from the repo root).
    2. Stop at the first step that fails and say which one.
    3. --from <module>: start at that step, so people don't rerun preprocessing every time.
    4. Skip a step with a clear message when its input files aren't there, e.g. the
       preprocessing steps when data/creditcard.csv or data/paysim.csv is missing (most of us
       download the processed files from Drive instead).
    5. Run src.checks after the last step.
"""

from src import config

STEPS = [
    ["src.preprocessing"],
    ["src.paysim_preprocessing"],
    ["src.imbalance"],
    ["src.lightgbm_model.train"],
    ["src.lightgbm_model.train", "--dataset", "paysim"],
    ["src.bilstm_model.sequences"],
    ["src.bilstm_model.train"],
    ["src.evaluation"],
    ["src.explainability"],
    ["src.checks"],
]


def main() -> None:
    # TODO (Kanishq)
    raise NotImplementedError


if __name__ == "__main__":
    main()
