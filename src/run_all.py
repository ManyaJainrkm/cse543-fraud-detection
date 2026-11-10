"""
MODULE 8: Run the Whole Pipeline
OWNER: Kanishq
RUN:   python -m src.run_all
       python -m src.run_all --from src.lightgbm_model.train   (start partway through)
       python -m src.run_all --skip src.bilstm_model.sequences --skip src.bilstm_model.train
RUNS LAST: proves the end-to-end run our plan promises.

GOAL
    One command that runs every step in order, so anyone (and our report) can show the
    pipeline works from processed data to results.

WHAT IT DOES
    1. Runs each step in STEPS in order with `python -m <module>` (a subprocess, from the repo root,
       with the same Python that runs this script).
    2. Stops at the first step that fails, says which one, and how to restart from it.
    3. --from <step>: starts at that step, so people don't rerun preprocessing every time.
       A step is named by its module (first match) or in full, e.g.
       --from "src.lightgbm_model.train --dataset paysim".
    4. Skips a step with a clear message when its input files aren't there, e.g. the
       preprocessing steps when data/creditcard.csv or data/paysim.csv is missing (most of us
       download the processed files from Drive instead).
    5. --skip <step> (repeatable): leaves a step out on purpose, e.g. a module that isn't finished yet.
    6. src.checks runs after the last step, and its result decides the exit code.
"""

import argparse
import subprocess
import sys
import time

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

ULB_SPLITS = [config.TRAIN_FILE, config.VAL_FILE, config.TEST_FILE]
PAYSIM_SPLITS = [config.PAYSIM_TRAIN_FILE, config.PAYSIM_VAL_FILE, config.PAYSIM_TEST_FILE]
RESAMPLED_TRAIN = [config.balanced_train_file(s) for s in config.IMBALANCE_STRATEGIES if s != "class_weight"]

# Files each step reads. Checked right before the step runs, so files an earlier step just
# wrote count. A step whose inputs are missing is skipped, not failed.
INPUTS = {
    "src.preprocessing": [config.RAW_CSV],
    "src.paysim_preprocessing": [config.PAYSIM_CSV],
    "src.imbalance": [config.TRAIN_FILE, config.VAL_FILE],
    "src.lightgbm_model.train": [*ULB_SPLITS, *RESAMPLED_TRAIN, config.CLASS_WEIGHTS_FILE],
    "src.lightgbm_model.train --dataset paysim": PAYSIM_SPLITS,
    "src.bilstm_model.sequences": ULB_SPLITS,
    "src.bilstm_model.train": [*ULB_SPLITS, config.CLASS_WEIGHTS_FILE],
    "src.evaluation": [],  # needs predictions; checked separately below
    "src.explainability": [config.model_file(config.LIGHTGBM, "class_weight"), config.TEST_FILE],
    "src.checks": [],
}


def step_name(step: list[str]) -> str:
    return " ".join(step)


def find_step(name: str) -> int:
    """Index of the step called `name`, matched in full first, then by module (first match)."""
    names = [step_name(step) for step in STEPS]
    if name in names:
        return names.index(name)
    for index, step in enumerate(STEPS):
        if step[0] == name:
            return index
    raise SystemExit(f"Unknown step {name!r}. Steps:\n  " + "\n  ".join(names))


def missing_inputs(step: list[str]) -> list[str]:
    name = step_name(step)
    missing = [path for path in INPUTS.get(name, []) if not path.exists()]
    if name == "src.evaluation" and not any(config.PREDICTIONS_DIR.glob("*.csv")):
        missing.append(config.PREDICTIONS_DIR / "*.csv")
    return [path.relative_to(config.ROOT).as_posix() for path in missing]


def run_step(step: list[str]) -> int:
    command = [sys.executable, "-m", *step]
    return subprocess.run(command, cwd=config.ROOT).returncode


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the whole fraud-detection pipeline in order.")
    parser.add_argument("--from", dest="start", metavar="STEP",
                        help="start at this step, e.g. src.lightgbm_model.train")
    parser.add_argument("--skip", action="append", default=[], metavar="STEP",
                        help="leave this step out (repeatable); a module name skips all its steps")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    start = find_step(args.start) if args.start else 0
    for name in args.skip:
        find_step(name)  # fail early on a typo
    skipped_on_purpose = set(args.skip)

    summary = []
    steps = STEPS[start:]
    for number, step in enumerate(steps, start=start + 1):
        name = step_name(step)
        header = f"[{number}/{len(STEPS)}] {name}"

        if name in skipped_on_purpose or step[0] in skipped_on_purpose:
            print(f"\n{header}: skipped (--skip)")
            summary.append((name, "skipped (--skip)", None))
            continue

        missing = missing_inputs(step)
        if missing:
            reason = "skipped, input not found: " + ", ".join(missing)
            print(f"\n{header}: {reason}")
            summary.append((name, reason, None))
            continue

        print(f"\n{'=' * 80}\n{header}\n{'=' * 80}", flush=True)
        started = time.perf_counter()
        code = run_step(step)
        seconds = time.perf_counter() - started

        if code != 0:
            summary.append((name, f"FAILED (exit code {code})", seconds))
            print_summary(summary)
            if name == "src.checks":
                print("\nThe pipeline ran, but src.checks found problems (listed above).")
            else:
                print(f"\nStopped: step {number} ({name}) failed with exit code {code}. Fix it, then rerun from it with:")
                print(f'  python -m src.run_all --from "{name}"')
            sys.exit(1)
        summary.append((name, "ok", seconds))

    print_summary(summary)
    print("\nPipeline finished.")


def print_summary(summary) -> None:
    print(f"\n{'=' * 80}\nSummary\n{'=' * 80}")
    width = max(len(name) for name, _, _ in summary)
    for name, status, seconds in summary:
        elapsed = f"{seconds:8.1f}s" if seconds is not None else " " * 9
        print(f"  {name:<{width}}  {elapsed}  {status}")


if __name__ == "__main__":
    main()
