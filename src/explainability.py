"""
MODULE 6: Explainability (SHAP / LIME)
OWNER: Rajguru
RUN:   python -m src.explainability
RUNS LAST: needs the saved models in config.MODELS_DIR.
EARLY-WEEK TASK: get SHAP/LIME working on a toy model so it's ready to run once the real models exist.

GOAL
    Explain WHY the models flag a transaction as fraud: the interpretability promise from our
    proposal that the reference repo doesn't have at all.

WHAT YOU NEED TO IMPLEMENT
    Models are not in git. Download them from the saved_models folder on the shared Drive
    (see "How files reach each other" in PLAN.md).
    1. LightGBM: load config.model_file(config.LIGHTGBM, <best strategy>) (ask Manya which is best).
       Use shap.TreeExplainer on a sample of config.TEST_FILE.
       Plots: global importance (shap.plots.beeswarm / bar) and 2-3 individual fraud cases
       (shap.plots.waterfall).
       Write this as a function that takes the model file and data file as inputs, so Kanishq can
       reuse it for the PaySim SHAP plot (config.model_file(config.PAYSIM_LIGHTGBM, "class_weight")
       on config.PAYSIM_TEST_FILE).
    2. BiLSTM: load config.model_file(config.BILSTM, "class_weight", "keras") with keras.models.load_model.
       Its input is 3-D (window x features), so the explanation is per feature per time step.
       LIME (lime.lime_tabular.LimeTabularExplainer) on a flattened window, or
       shap.KernelExplainer on a small background sample, are the safer choices.
       Coordinate with Swati on the input shape.
    3. Save plots to config.FIGURES_DIR and write a short interpretation: which V-features
       drive fraud flags, and whether the two models agree.

KEEP IT FAST
    KernelExplainer and LIME are slow; explain ~100-500 test rows, not all 57k.
"""

from src import config


def explain_lightgbm(model_path, data_path, output_prefix: str) -> None:
    # TODO (Rajguru): reusable for both ULB and PaySim; save plots with output_prefix in the file name
    raise NotImplementedError


def explain_bilstm() -> None:
    # TODO (Rajguru)
    raise NotImplementedError


def main() -> None:
    # TODO (Rajguru): replace "class_weight" with the best strategy once Manya confirms it
    explain_lightgbm(config.model_file(config.LIGHTGBM, "class_weight"), config.TEST_FILE, "lightgbm")
    explain_bilstm()


if __name__ == "__main__":
    main()
