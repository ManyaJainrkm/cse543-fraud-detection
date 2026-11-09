"""
MODULE 6: Explainability (SHAP / LIME)
OWNER: Rajguru
RUN:   python -m src.explainability
RUNS LAST: needs the saved models in config.MODELS_DIR.

GOAL
    Explain WHY the models flag a transaction as fraud.

WHAT THIS MODULE IMPLEMENTS
    1. LightGBM:
       - SHAP TreeExplainer
       - Global SHAP feature importance
       - SHAP beeswarm plot
       - 2-3 individual fraud-case waterfall plots
       - Reusable for both ULB and PaySim

    2. BiLSTM:
       - Placeholder until Swati's final model/input shape is available.
"""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import shap

from src import config


# ---------------------------------------------------------------------
# Explainability settings
# ---------------------------------------------------------------------

# The project asks us to keep SHAP reasonably fast rather than
# explaining the entire ~57k-row test set.
SHAP_SAMPLE_SIZE = 500

# Number of actual fraud transactions to explain individually.
FRAUD_CASES_TO_EXPLAIN = 3

# Maximum number of features shown in global and local plots.
MAX_FEATURES_GLOBAL = 20
MAX_FEATURES_LOCAL = 15


# ---------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------

def _detect_target(frame: pd.DataFrame) -> str:
    """
    Detect the target column from the dataset.

    ULB:
        Class

    PaySim:
        isFraud
    """
    if config.TARGET in frame.columns:
        return config.TARGET

    if config.PAYSIM_TARGET in frame.columns:
        return config.PAYSIM_TARGET

    raise ValueError(
        f"Could not find target column. Expected either "
        f"{config.TARGET!r} or {config.PAYSIM_TARGET!r}."
    )


def _prepare_features(
    frame: pd.DataFrame,
    target: str,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Prepare the dataset in the same way as the LightGBM training code.

    Removes:
        - target
        - row_id
        - Time_raw

    Boolean features are converted to integers, matching the
    LightGBM training pipeline.
    """
    if target not in frame.columns:
        raise ValueError(
            f"Target column {target!r} was not found in the dataset."
        )

    y = frame[target].astype(int)

    features = frame.drop(
        columns=[target, "row_id", "Time_raw"],
        errors="ignore",
    ).copy()

    # Match src/lightgbm_model/train.py
    bool_columns = features.select_dtypes(include="bool").columns

    if len(bool_columns) > 0:
        features[bool_columns] = features[bool_columns].astype(int)

    return features, y


def _get_model_feature_names(model) -> list[str]:
    """
    Get the exact feature names used by the trained LightGBM model.
    """
    feature_names = getattr(model, "feature_name_", None)

    if feature_names:
        return list(feature_names)

    # Fallback for LightGBM Booster objects.
    if hasattr(model, "booster_"):
        return list(model.booster_.feature_name())

    if hasattr(model, "feature_name"):
        return list(model.feature_name())

    raise ValueError(
        "Could not determine the feature names used by the LightGBM model."
    )


def _match_model_features(
    model,
    features: pd.DataFrame,
) -> pd.DataFrame:
    """
    Match the explanation data to the exact feature set and ordering
    expected by the trained LightGBM model.
    """
    model_features = _get_model_feature_names(model)

    missing = [
        column
        for column in model_features
        if column not in features.columns
    ]

    if missing:
        raise ValueError(
            "The explanation dataset is missing model features: "
            + ", ".join(missing)
        )

    # Select and order columns exactly as the trained model expects.
    return features.loc[:, model_features]


def _save_shap_bar_plot(
    shap_values,
    output_path: Path,
) -> None:
    """Save the global SHAP bar plot."""
    shap.plots.bar(
        shap_values,
        max_display=MAX_FEATURES_GLOBAL,
        show=False,
    )

    plt.tight_layout()
    plt.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )
    plt.close()


def _save_shap_beeswarm_plot(
    shap_values,
    output_path: Path,
) -> None:
    """Save the global SHAP beeswarm plot."""
    shap.plots.beeswarm(
        shap_values,
        max_display=MAX_FEATURES_GLOBAL,
        show=False,
    )

    plt.tight_layout()
    plt.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )
    plt.close()


def _save_waterfall_plot(
    explanation,
    output_path: Path,
) -> None:
    """Save one individual SHAP waterfall plot."""
    shap.plots.waterfall(
        explanation,
        max_display=MAX_FEATURES_LOCAL,
        show=False,
    )

    plt.tight_layout()
    plt.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )
    plt.close()


def _write_interpretation(
    shap_values,
    output_path: Path,
) -> None:
    """
    Write a short machine-generated interpretation of the global SHAP
    results.

    The final report interpretation can be refined after inspecting the
    generated plots.
    """
    mean_abs_shap = (
        pd.Series(
            abs(shap_values.values).mean(axis=0),
            index=shap_values.feature_names,
        )
        .sort_values(ascending=False)
    )

    top_features = mean_abs_shap.head(10)

    lines = [
        "LightGBM SHAP Interpretation",
        "============================",
        "",
        "Top features by mean absolute SHAP value:",
        "",
    ]

    for rank, (feature, value) in enumerate(top_features.items(), start=1):
        lines.append(
            f"{rank}. {feature}: {value:.6f}"
        )

    lines.extend(
        [
            "",
            "Interpretation:",
            "The features above have the largest average absolute "
            "contribution to the LightGBM model output in the sampled "
            "test transactions.",
            "",
            "For individual fraud cases, the corresponding waterfall "
            "plots show which features push the prediction toward or "
            "away from the fraud class.",
            "",
            "Note:",
            "The final report should compare these LightGBM drivers "
            "with the BiLSTM explanation results once the BiLSTM "
            "explainability implementation is complete.",
        ]
    )

    output_path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


# ---------------------------------------------------------------------
# LightGBM SHAP
# ---------------------------------------------------------------------

def explain_lightgbm(
    model_path,
    data_path,
    output_prefix: str,
) -> None:
    """
    Generate SHAP explanations for a LightGBM model.

    Parameters
    ----------
    model_path:
        Path to the saved LightGBM .joblib model.

    data_path:
        Path to the processed test .parquet dataset.

    output_prefix:
        Prefix used for all generated output files.

    Generated files
    ---------------
    <output_prefix>_shap_bar.png
        Global SHAP feature importance.

    <output_prefix>_shap_beeswarm.png
        Global SHAP beeswarm plot.

    <output_prefix>_fraud_1_waterfall.png
    <output_prefix>_fraud_2_waterfall.png
    <output_prefix>_fraud_3_waterfall.png
        Individual explanations for actual fraud transactions.

    <output_prefix>_interpretation.txt
        Short summary of the global SHAP results.

    The function is intentionally reusable for both ULB and PaySim.
    """

    model_path = Path(model_path)
    data_path = Path(data_path)

    # ---------------------------------------------------------------
    # Validate input paths
    # ---------------------------------------------------------------

    if not model_path.exists():
        raise FileNotFoundError(
            f"LightGBM model not found: {model_path}"
        )

    if not data_path.exists():
        raise FileNotFoundError(
            f"Test data not found: {data_path}"
        )

    # ---------------------------------------------------------------
    # Load model
    # ---------------------------------------------------------------

    print(f"Loading LightGBM model:")
    print(f"  {model_path}")

    model = joblib.load(model_path)

    # ---------------------------------------------------------------
    # Load test data
    # ---------------------------------------------------------------

    print("Loading test data:")
    print(f"  {data_path}")

    frame = pd.read_parquet(data_path)

    # ---------------------------------------------------------------
    # Prepare features
    # ---------------------------------------------------------------

    target = _detect_target(frame)

    features, y_true = _prepare_features(
        frame,
        target,
    )

    # Match exact feature names/order used by the trained model.
    features = _match_model_features(
        model,
        features,
    )

    print()
    print("Dataset information")
    print("-------------------")
    print(f"Dataset:       {data_path.name}")
    print(f"Target:        {target}")
    print(f"Rows:          {len(features):,}")
    print(f"Features:      {len(features.columns)}")
    print(f"Fraud cases:   {int(y_true.sum()):,}")
    print()

    # ---------------------------------------------------------------
    # Create output directory
    # ---------------------------------------------------------------

    config.FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ---------------------------------------------------------------
    # Select reproducible SHAP sample
    # ---------------------------------------------------------------

    sample_size = min(
        SHAP_SAMPLE_SIZE,
        len(features),
    )

    sample_features = features.sample(
        n=sample_size,
        random_state=config.RANDOM_STATE,
    )

    print(
        f"Calculating SHAP values for "
        f"{sample_size:,} transactions..."
    )

    # ---------------------------------------------------------------
    # TreeExplainer
    # ---------------------------------------------------------------

    explainer = shap.TreeExplainer(model)

    shap_values = explainer(
        sample_features
    )

    # ---------------------------------------------------------------
    # Global SHAP bar plot
    # ---------------------------------------------------------------

    bar_path = (
        config.FIGURES_DIR
        / f"{output_prefix}_shap_bar.png"
    )

    print(f"Creating global SHAP bar plot:")
    print(f"  {bar_path}")

    _save_shap_bar_plot(
        shap_values,
        bar_path,
    )

    # ---------------------------------------------------------------
    # Global SHAP beeswarm plot
    # ---------------------------------------------------------------

    beeswarm_path = (
        config.FIGURES_DIR
        / f"{output_prefix}_shap_beeswarm.png"
    )

    print(f"Creating SHAP beeswarm plot:")
    print(f"  {beeswarm_path}")

    _save_shap_beeswarm_plot(
        shap_values,
        beeswarm_path,
    )

    # ---------------------------------------------------------------
    # Individual fraud cases
    # ---------------------------------------------------------------

    fraud_indices = y_true[
        y_true == 1
    ].index.tolist()

    if not fraud_indices:
        print(
            "No fraud cases were found in the test dataset."
        )

        interpretation_path = (
            config.FIGURES_DIR
            / f"{output_prefix}_interpretation.txt"
        )

        _write_interpretation(
            shap_values,
            interpretation_path,
        )

        print(
            f"Saved interpretation:"
            f"\n  {interpretation_path}"
        )

        return

    # Explain at most three actual fraud transactions.
    fraud_indices = fraud_indices[
        :FRAUD_CASES_TO_EXPLAIN
    ]

    print()
    print(
        f"Creating waterfall plots for "
        f"{len(fraud_indices)} fraud cases..."
    )

    fraud_features = features.loc[
        fraud_indices
    ]

    fraud_explanations = explainer(
        fraud_features
    )

    for position, (row_index, explanation) in enumerate(
        zip(
            fraud_indices,
            fraud_explanations,
        ),
        start=1,
    ):
        # Get the original row_id when available.
        if "row_id" in frame.columns:
            original_row_id = frame.loc[
                row_index,
                "row_id",
            ]
        else:
            original_row_id = row_index

        waterfall_path = (
            config.FIGURES_DIR
            / (
                f"{output_prefix}_fraud_"
                f"{position}_waterfall.png"
            )
        )

        print(
            f"  Fraud case {position}: "
            f"row_id={original_row_id}"
        )

        _save_waterfall_plot(
            explanation,
            waterfall_path,
        )

    # ---------------------------------------------------------------
    # Short interpretation
    # ---------------------------------------------------------------

    interpretation_path = (
        config.FIGURES_DIR
        / f"{output_prefix}_interpretation.txt"
    )

    _write_interpretation(
        shap_values,
        interpretation_path,
    )

    # ---------------------------------------------------------------
    # Print completion summary
    # ---------------------------------------------------------------

    print()
    print("SHAP analysis complete.")
    print()
    print("Generated files:")
    print(f"  {bar_path}")
    print(f"  {beeswarm_path}")

    for position in range(
        1,
        len(fraud_indices) + 1,
    ):
        print(
            "  "
            f"{config.FIGURES_DIR / f'{output_prefix}_fraud_{position}_waterfall.png'}"
        )

    print(f"  {interpretation_path}")


# ---------------------------------------------------------------------
# BiLSTM SHAP / LIME
# ---------------------------------------------------------------------

def explain_bilstm() -> None:
    """
    BiLSTM explainability will be implemented after the final BiLSTM
    model and sequence input shape are available.

    The project specification requires a 3-D input:
        (n_windows, k + 1, n_features)

    LIME on flattened windows or SHAP KernelExplainer are the intended
    approaches.
    """
    raise NotImplementedError(
        "BiLSTM explainability requires the completed BiLSTM model "
        "and confirmed sequence input shape."
    )


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main() -> None:
    """
    Run the LightGBM explainability analysis.

    We intentionally do not call explain_bilstm() yet because the
    BiLSTM training implementation is not complete.
    """

    explain_lightgbm(
        config.model_file(
            config.LIGHTGBM,
            "class_weight",
        ),
        config.TEST_FILE,
        "lightgbm_class_weight",
    )


if __name__ == "__main__":
    main()