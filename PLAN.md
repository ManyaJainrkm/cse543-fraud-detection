# Implementation Plan: Group 4

**CSE 543: Information Assurance & Security**
**Detecting Credit Card and Digital Wallet Fraud Using LightGBM and BiLSTM Models**

> Revised plan. Changes from the first version are listed in [What changed in this revision](#what-changed-in-this-revision) at the bottom.

## What we are building

For the implementation phase, we are building a working fraud-detection system that compares two models on the same
dataset: **LightGBM** (gradient-boosted trees) and a **BiLSTM** (deep learning). We used an existing public repository
(Imran-Roshan's *Credit_Card_Fraud_Detection_LightGBM-ML-BiLSTM-DL*) as a reference. We are recreating it as our own
repository, getting it to run properly, and improving on it.

**Important context:** the reference repository doesn't run end-to-end. It never saves the trained models, its
preprocessing breaks on raw columns, it has data leakage (it uses the test set for validation), its BiLSTM reshapes
each single transaction into a length-1 "sequence," and it doesn't handle class imbalance at all. So we aren't copying
it. We're rebuilding it correctly and adding what it's missing. Every part of our project fixes a real gap in the
original, which is what makes it our own work.

**Dataset:** the Kaggle ULB Credit Card Fraud dataset (284,807 transactions, 492 frauds, target column `Class`). This is
the same dataset most of our reference papers use.

### Scope note: digital wallets

The ULB dataset contains **credit card transactions only**; there are no digital-wallet transactions in it. Our
experiments therefore evaluate credit card fraud. In the report, we discuss how the same pipeline would carry over to
digital-wallet data (similar tabular transaction features, same extreme class imbalance) and name that as future work,
rather than claiming wallet results we don't have.

## The two things we add on top of the base repo

These are the things our project proposal promised that the original repository lacks, so adding them makes our
implementation match our proposal.

1. **Class imbalance handling.** The original repo ignores class imbalance completely, a serious flaw for fraud data
   where only 0.17% of transactions are fraudulent. We add SMOTE, random undersampling, and class weighting (applied to
   the **training set only**) and compare which works best.
2. **Explainability (SHAP / LIME).** The original has none. We add SHAP and LIME to explain why the models flag a
   transaction as fraud, which is the interpretability piece from our proposal.

## Methodology decisions (apply to everyone)

### 1. Train / validation / test split

We use **one fixed, stratified three-way split**: 60% train, 20% validation, 20% test (`RANDOM_STATE = 42`).

| Split | Used for | Never used for |
|---|---|---|
| **Train** | Fitting the scaler, resampling (SMOTE etc.), fitting models | — |
| **Validation** | Hyperparameter tuning, early stopping, choosing the decision threshold, comparing imbalance strategies | Final reported numbers |
| **Test** | Final evaluation, **once**, at the end | Any tuning or choices of any kind |

This is how we fix the reference repo's leakage: if anyone tunes, early-stops, or picks a threshold on the test set,
the test results stop being an honest estimate. The scaler for `Time` and `Amount` is also fit on the training set only.

### 2. Which imbalance strategies apply to which model

SMOTE and random undersampling produce **unordered rows** (SMOTE rows are synthetic and have no position in time), so
they can't be fed into time-ordered sequences for the BiLSTM.

| Strategy | LightGBM | BiLSTM |
|---|---|---|
| None (baseline) | ✅ | ✅ |
| SMOTE | ✅ | ✖ (synthetic rows can't be placed in a sequence) |
| Random undersampling | ✅ | ✖ (breaks the time order) |
| Class weighting | ✅ | ✅ |

The **headline model comparison** is LightGBM vs. BiLSTM, **both with class weighting**, so both models handle
imbalance the same way. We also report LightGBM's best strategy overall.

### 3. How the BiLSTM uses sequences

The ULB dataset has **no card or customer ID**, so we can't build per-cardholder transaction histories. Instead:

- Sort all transactions by `Time`.
- For each transaction, build a window of the **previous k transactions plus itself**. The window's label is the label
  of that last transaction.
- The window **ends at the transaction being classified**, so the model only uses past context, as it would in a
  real-time system.
- Each window belongs to train, validation, or test according to its last transaction's split.

In the report, we describe this honestly: the sequence captures the recent **stream** of transactions (bursts and
patterns in time), not a single customer's history. This is still a real improvement over the reference repo's
length-1 "sequences."

## Work distribution

| Member / Role | Task | Deliverable |
|---|---|---|
| **Vaibhav**<br>Data & Preprocessing | Loads the ULB dataset, scales `Time` and `Amount` (V1–V28 are already PCA-transformed) with the scaler **fit on training data only**, creates **one stratified train / validation / test split**, and saves it to `data/processed/` so everyone uses the identical split. Keeps each row's original index (`row_id`) and raw `Time` for the BiLSTM. | Clean preprocessed train, validation, and test files everyone else loads. Fixes the repo's broken preprocessing and sets up the leakage fix. |
| **Siddarthan**<br>Class Imbalance Handling | Implements SMOTE, random undersampling, and class weighting on the **training set only**, never validation or test. Compares the strategies on the **validation set**. | The balanced training sets, class weights for both models, and a short comparison of which method works best. This is the repo's biggest omission. |
| **Tejas**<br>LightGBM Model | Builds and trains LightGBM with each imbalance strategy, **tuning and early-stopping on the validation set**, and saves each trained model (the original never saved models). | Trained LightGBM models plus their predictions on the fixed test set, in the shared results format. |
| **Swati**<br>BiLSTM Model | Builds a BiLSTM on **past-only windows of time-ordered transactions** (see Methodology §3), not the original's length-1 reshape. Uses **class weighting** for imbalance; early-stops on the validation set; saves the trained model. | Trained BiLSTM plus test-set predictions in the shared results format. This is the hardest build. |
| **Manya**<br>Evaluation & Comparison | Defines the shared results format. Takes both models' predictions on the identical test set and computes Precision, Recall, F1, ROC-AUC, PR-AUC, and confusion matrices, with the decision threshold **chosen on the validation set**. Verifies both models were scored on the same test rows. | The final comparison tables and figures for the report and presentation, led by PR-AUC (the most informative metric at 0.17% fraud). |
| **Rajguru**<br>Explainability (SHAP / LIME) | Applies SHAP to LightGBM, and LIME (or SHAP's KernelExplainer) to the BiLSTM, to explain which features drive fraud flags. | Feature-importance plots plus a short interpretation, including whether the two models rely on the same features. This is our proposal's interpretability promise, absent from the repo. |

## Plan for the coming week

The pipeline runs in order, so some parts must go first.

**First: Vaibhav and Siddarthan.** Everyone else depends on them, so please prioritize these early in the week.
Vaibhav produces the preprocessed train/validation/test split; Siddarthan produces the balanced training sets and class
weights. Nothing else can be finalized until these two handoffs are done, so aim to have them ready by mid-week.

**Then: Tejas and Swati.** Build the models once the preprocessed and balanced data is available. Tejas's LightGBM is
the more straightforward build. Swati's BiLSTM is the hardest, so Swati, please start on the windowing approach now
(choosing the window length k), even before the data is final, so you aren't starting from zero mid-week.

**Last: Manya and Rajguru.** Evaluation and explainability both need the trained models, so these come toward the end
of the week. In the meantime, Manya sets up the shared results format so both models write predictions the same way,
and Rajguru sets up the SHAP/LIME scaffolding on a toy model so it's ready to run as soon as the models exist.

## Shared setup

We all work from this private GitHub repository. The README covers setup, the folder layout, and how to run each step.

- **Shared settings:** paths, the random seed, split sizes, and file formats live in `src/config.py`. Don't change
  them without telling the group.
- **Shared results format:** each model writes one predictions file per strategy,
  `results/predictions/<model>_<strategy>.csv`, with exactly three columns: `row_id`, `y_true`, `y_score` (predicted
  fraud probability).
- **Never commit** the dataset, the processed data, or model files. They're large and listed in `.gitignore`. Each
  person downloads the dataset from Kaggle directly (see `data/README.md`) and regenerates the rest by running the
  pipeline.

**Goal for the week:** a working end-to-end pipeline, both models trained and evaluated on the same split, the
imbalance comparison done, and explainability plots produced. Then we assemble the results into the report and
presentation.

## What changed in this revision

1. **Added a validation set.** The first version had only train/test, which would have forced tuning and early
   stopping onto the test set: the same leakage we're fixing in the reference repo.
2. **Matched imbalance strategies to models.** SMOTE and undersampling can't be used with time-ordered sequences, so
   the BiLSTM uses class weighting, and the headline comparison is class-weighted LightGBM vs. class-weighted BiLSTM.
3. **Defined how the BiLSTM builds sequences.** The dataset has no card ID, so we use past-only windows over the
   time-ordered transaction stream and describe that honestly in the report.
4. **Added a scope note on digital wallets.** The dataset is credit card only; wallet data is discussed as future work.
5. **Moved the shared setup from Drive to GitHub** and defined the shared results format.
