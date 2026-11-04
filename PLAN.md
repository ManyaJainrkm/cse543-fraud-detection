# Implementation Plan: Group 4

**CSE 543: Information Assurance & Security**
**Detecting Credit Card and Digital Wallet Fraud Using LightGBM and BiLSTM Models**

> ## ⚠️ Before you start: required reading for everyone
> Read **[`PLAN.md`](PLAN.md)** and **[`README.md`](README.md)** carefully, in full, **before** writing any code or setting anything up.
> - **PLAN.md**: the methodology decisions everyone must follow (train/validation/test split, which imbalance methods apply to which model, how the BiLSTM builds sequences, the digital-wallet extension) and your role in detail.
> - **README.md**: setup (Python 3.12 environment, dataset download), folder structure, how to run the pipeline, and our git rules.
> - Your module file in `src/` also has instructions at the top.
>
> If anything is unclear, ask in the group chat **before** you start, not after building on a wrong assumption.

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

**Datasets at a glance.** We use two public Kaggle datasets. Neither is stored in the repo (see `data/README.md`).

| | Credit card dataset ("ULB") | Digital-wallet dataset ("PaySim") |
|---|---|---|
| **Full name on Kaggle** | Credit Card Fraud Detection, by the Machine Learning Group of ULB (Université Libre de Bruxelles) | Synthetic Financial Datasets For Fraud Detection (PaySim) |
| **Link** | https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud | https://www.kaggle.com/datasets/ealaxi/paysim1 |
| **What it is** | Real card transactions by European cardholders over two days (September 2013). 284,807 transactions, 492 frauds (0.17%). Columns `V1`–`V28` are anonymized with PCA; `Time`, `Amount`, and the label `Class` are not. | Simulated mobile-money (digital wallet) transactions, generated from one month of real logs of a mobile-money service. About 6.3M rows; label `isFraud`. |
| **Size** | ≈150 MB | ≈493 MB |
| **Save it as** | `data/creditcard.csv` | `data/paysim.csv` |
| **Who downloads it** | Vaibhav (raw file). Everyone else can use Vaibhav's processed files instead | Vaibhav only |
| **Who preprocesses it** | **Vaibhav** (`src/preprocessing.py`) | **Vaibhav** (`src/paysim_preprocessing.py`) |
| **Used for** | All main experiments: both models, imbalance comparison, SHAP/LIME | One LightGBM experiment + one SHAP plot (see Methodology §4) |

In this plan, **"ULB" always means the credit card dataset** and **"PaySim" always means the digital-wallet dataset**.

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
| None (baseline) | ✅ | ✖ (not run; the headline comparison uses class weighting) |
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

We also state this limitation in the report: the split is random, not by time, so a window can contain transactions
from other splits as past context (for example, a training window can include a test transaction). Only their
features are used, never their labels, and each window is scored only under its last transaction's split.

### 4. Digital-wallet extension (PaySim)

Our title covers credit card **and** digital-wallet fraud, but ULB is credit card only. To cover digital wallets
without doubling everyone's work, we run **one focused experiment** on PaySim. **Our TA has approved this scope.**

- **Model:** LightGBM with class weighting only (reusing Tejas's training code). LightGBM is the standard model for
  tabular transaction data, so it's a fair test of whether our approach carries over.
- **Data:** a stratified random sample of 1,000,000 rows (the full file is about 6.3M rows), so the fraud rate stays
  realistic. Same 60/20/20 split rule, same "tune on validation, test once" rule.
- **Dropped columns:** account IDs, and `isFlaggedFraud` (the old system's rule-based flag, which would leak the label).
- **Reported:** its own results table and one SHAP plot. It's a different dataset, so we don't rank it against the
  ULB results.
- **Not done on PaySim:** the BiLSTM and the imbalance-method comparison. Both are covered on ULB, and repeating them
  wouldn't add new findings for the cost.

Expect very high PaySim scores: its account-balance columns make fraud easy to spot (fraud tends to empty the account).
We say this in the report rather than presenting it as a breakthrough.

## Work distribution

| Member / Role | Task | Deliverable |
|---|---|---|
| **Vaibhav**<br>Data & Preprocessing (both datasets) | **Owns all preprocessing.** **(1) Credit card (ULB):** loads `data/creditcard.csv`, scales `Time` and `Amount` (V1–V28 are already PCA-transformed) with the scaler **fit on training data only**, creates **one stratified train / validation / test split**, and keeps each row's original index (`row_id`) and raw `Time` for the BiLSTM. **(2) PaySim (§4):** loads `data/paysim.csv`, takes the 1M-row stratified sample, drops the leaking columns, one-hot encodes `type`, and applies the same split and scaling rules. **(3) Shares the outputs:** uploads the processed files to the team's shared Google Drive folder (see “How the processed data reaches everyone” below) and posts the class counts per split in the group chat. | Two sets of clean train / validation / test files (ULB and PaySim) that everyone loads, plus the scripts that regenerate them. Fixes the repo's broken preprocessing and sets up the leakage fix. |
| **Siddarthan**<br>Class Imbalance Handling | Implements SMOTE, random undersampling, and class weighting on the **training set only**, never validation or test. Compares the strategies on the **validation set**. | The balanced training sets, class weights for both models, and a short comparison of which method works best. This is the repo's biggest omission. |
| **Tejas**<br>LightGBM Model | Builds and trains LightGBM with each imbalance strategy, **tuning and early-stopping on the validation set**, and saves each trained model (the original never saved models). Writes the script so it takes the dataset (ULB or PaySim) as a setting, so it can also train on PaySim (§4). | Trained LightGBM models plus their predictions on the validation and fixed test sets, in the shared results format. |
| **Swati**<br>BiLSTM Model | Builds, tunes, and trains the BiLSTM model on Ishansh's time-ordered windows (see Methodology §3), not the original's length-1 reshape. Uses **class weighting** for imbalance; tunes and early-stops on the validation set; saves the trained model. | Trained BiLSTM plus validation and test predictions in the shared results format. |
| **Ishansh**<br>BiLSTM Sequence Pipeline (Time Series) | Builds the time-series side of the BiLSTM: sorts transactions by time, creates **past-only windows** (previous k transactions + the current one), assigns each window to train/validation/test, and runs a **window-length study** (k = 5, 10, 20) on the validation set to choose k. | Reusable sequence-building code Swati trains on, plus a window-length comparison table that justifies our choice of k in the report. |
| **Manya**<br>Evaluation & Comparison | Defines the shared results format. Takes both models' predictions on the identical test set and computes Precision, Recall, F1, ROC-AUC, PR-AUC, and confusion matrices, with the decision threshold **chosen on the validation set**. Verifies both models were scored on the same test rows. Also scores Kanishq's PaySim predictions. Leads the group and reviews and merges PRs. | The final comparison tables and figures for the report and presentation, led by PR-AUC (the most informative metric at 0.17% fraud), plus the PaySim results table. |
| **Rajguru**<br>Explainability (SHAP / LIME) | Applies SHAP to LightGBM, and LIME (or SHAP's KernelExplainer) to the BiLSTM, to explain which features drive fraud flags. Writes the LightGBM SHAP function so it takes the model and data file as inputs, so it can be reused on PaySim. | Feature-importance plots plus a short interpretation, including whether the two models rely on the same features. This is our proposal's interpretability promise, absent from the repo. |
| **Kanishq**<br>Integration & Digital-Wallet Experiment | **(1) Environment:** installs `requirements.txt` in a fresh Python 3.12 environment, fixes or reports any problems, and helps teammates with setup. **(2) Checks:** writes `src/checks.py`, which verifies every shared file against `src/config.py` (row counts, columns, no overlap between splits, prediction format). **(3) Full run:** writes `src/run_all.py`, which runs the whole pipeline in order. **(4) Digital-wallet extension (§4):** runs Tejas's LightGBM script on Vaibhav's PaySim files and makes the PaySim SHAP plot with Rajguru's function. | Checks everyone runs before opening a PR, a one-command end-to-end run, and the trained PaySim model, predictions, and SHAP plot. |

### How the processed data reaches everyone

Vaibhav's scripts write the processed files to `data/processed/`. Everyone else gets them in **one of two ways**; both
give identical files:

1. **Download (easiest):** Vaibhav uploads the contents of his `data/processed/` folder to our shared Google Drive folder.
   Download them into your own `data/processed/` folder. You then don't need the raw dataset at all.
2. **Regenerate:** download `data/creditcard.csv` from Kaggle and run `python -m src.preprocessing` yourself. The fixed
   random seed and pinned package versions give the identical split.

**Check:** whichever way you choose, compare your class counts per split with the ones Vaibhav posts in the group chat.

**Format:** the processed files are **Parquet** (`.parquet`), not CSV. Parquet is smaller and keeps column types
exactly, and all our code reads it (`pandas.read_parquet`). If you want to inspect the data in Excel, export a copy
to CSV; don't change the files the pipeline uses.

**Not GitHub:** processed data stays out of the repo, like the raw data. It would bloat the git history every time
it's regenerated.

### How files reach each other

**Shared Drive folder:** [Pipeline Files](https://drive.google.com/drive/folders/18XDcvcABah9IehfjgfthKedGCfD2GEao?usp=drive_link)

| Files | Written by | Used by | Shared through |
|---|---|---|---|
| `train`, `val`, `test` and `paysim_*` `.parquet` | Vaibhav | Everyone | Drive: `processed/` |
| `train_<strategy>.parquet`, `class_weights.json` | Siddarthan | Tejas, Swati | Drive: `processed/` |
| Trained models from `saved_models/` | Tejas, Swati, Kanishq (PaySim) | Rajguru, Kanishq | Drive: `saved_models/` |
| Prediction CSVs from `results/predictions/` | Tejas, Swati, Kanishq (PaySim) | Manya | Git, through your PR |

## Plan for the coming week

The pipeline runs in order, so some parts must go first.

**First: Vaibhav and Siddarthan.** Everyone else depends on them, so please prioritize these early in the week.
Vaibhav produces the preprocessed train/validation/test split (ULB first, since everyone needs it; PaySim after); Siddarthan produces the balanced training sets and class
weights. Nothing else can be finalized until these two handoffs are done, so aim to have them ready by mid-week.

**Then: Tejas, Swati, and Ishansh.** Build the models once the preprocessed and balanced data is available. The BiLSTM
is the hardest build, so it's split in two: Ishansh builds the time-ordered windows and Swati builds the model. Both
can start now: Ishansh on the raw data sorted by time, Swati on a first version of the model, so the window-length
study can run as soon as both pieces exist. Agree on the input shape early.

**Any time: Kanishq.** The environment check and `src/checks.py` can start now, since the processed data is ready.
`src/run_all.py` comes together as modules land, and the PaySim run starts once Tejas's script supports
`--dataset paysim`.

**Last: Manya and Rajguru.** Evaluation and explainability both need the trained models, so these come toward the end
of the week. In the meantime, Manya sets up the shared results format so both models write predictions the same way,
and Rajguru sets up the SHAP/LIME scaffolding on a toy model so it's ready
to run as soon as the models exist.

## Shared setup

We all work from this private GitHub repository. The README covers setup, the folder layout, and how to run each step.

- **Shared settings:** paths, the random seed, split sizes, and file formats live in `src/config.py`. Don't change
  them without telling the group.
- **Shared results format:** each model writes two predictions files per strategy:
  `results/predictions/<model>_<strategy>.csv` for the test set and `results/predictions/val/<model>_<strategy>.csv`
  for the validation set (PaySim: `paysim_lightgbm_class_weight.csv`), with exactly three columns: `row_id`, `y_true`,
  `y_score` (predicted fraud probability). The decision threshold is chosen on the validation file.
- **Never commit** the dataset, the processed data, or model files. They're large and listed in `.gitignore`.
  Download the processed files from the shared Drive folder, or download the ULB dataset from Kaggle (see
  `data/README.md`) and regenerate them. Only Vaibhav needs the raw PaySim file.
- **Git:** everyone works on their own branch and opens a PR into `main`. See "Daily git workflow" in the README.

**Goal for the week:** a working end-to-end pipeline, both models trained and evaluated on the same split, the
imbalance comparison done, explainability plots produced, and the PaySim LightGBM result for the digital-wallet part.
Then we assemble the results into the report and presentation.

## What changed in this revision

1. **Added a validation set.** The first version had only train/test, which would have forced tuning and early
   stopping onto the test set: the same leakage we're fixing in the reference repo.
2. **Matched imbalance strategies to models.** SMOTE and undersampling can't be used with time-ordered sequences, so
   the BiLSTM uses class weighting, and the headline comparison is class-weighted LightGBM vs. class-weighted BiLSTM.
3. **Defined how the BiLSTM builds sequences.** The dataset has no card ID, so we use past-only windows over the
   time-ordered transaction stream and describe that honestly in the report.
4. **Added a digital-wallet experiment.** ULB is credit card only, so we added a focused PaySim experiment
   (LightGBM with class weighting, plus SHAP), approved by our TA, to cover the digital-wallet part of our title
   with minimal extra work. Vaibhav preprocesses PaySim; Manya runs and evaluates the experiment.
5. **Split the BiLSTM work between two members.** Ishansh joined the group and owns the time-series sequence pipeline
   and window-length study; Swati owns the BiLSTM model itself.
6. **Vaibhav owns preprocessing for both datasets** and shares the processed files in a shared Google Drive folder,
   so teammates don't each have to download and preprocess the raw data.
7. **Moved the shared setup from Drive to GitHub**, defined the shared results format, and added required reading
   (PLAN.md and README.md) before starting.
8. **Fixed the setup before work started:** corrected the split to a true 60/20/20, added validation predictions so
   the threshold can be chosen on validation, separated PaySim's files from ULB's, gave Ishansh a separate
   module file, removed the BiLSTM no-weighting baseline, defined how every file is shared, and moved to one branch
   per person.
9. **Kanishq joined the group** and owns integration (environment check, `src/checks.py`, `src/run_all.py`) and the
   PaySim experiment run and SHAP plot, which moved from Manya. Manya still scores the PaySim predictions and leads
   the group.
