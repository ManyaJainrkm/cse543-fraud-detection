# Detecting Credit Card and Digital Wallet Fraud Using LightGBM and BiLSTM Models

**CSE 543: Information Assurance & Security, Group 4**

We compare two models for fraud detection on the same dataset and the same train/validation/test split:
**LightGBM** (gradient-boosted trees) and a **BiLSTM** (deep learning on transaction sequences), on credit card data.
A focused LightGBM experiment on **PaySim mobile-money data** covers digital-wallet fraud (scope approved by our TA).

📋 **Full implementation plan, methodology decisions, and work division: [`PLAN.md`](PLAN.md)**

> ## ⚠️ Before you start: required reading for everyone
> Read **[`PLAN.md`](PLAN.md)** and **[`README.md`](README.md)** carefully, in full, **before** writing any code or setting anything up.
> - **PLAN.md**: the methodology decisions everyone must follow (train/validation/test split, which imbalance methods apply to which model, how the BiLSTM builds sequences, the digital-wallet extension) and your role in detail.
> - **README.md**: setup (Python 3.12 environment, dataset download), folder structure, how to run the pipeline, and our git rules.
> - Your module file in `src/` also has instructions at the top.
>
> If anything is unclear, ask in the group chat **before** you start, not after building on a wrong assumption.

## Reference and what we add

This project uses Imran-Roshan's public repository
*Credit_Card_Fraud_Detection_LightGBM-ML-BiLSTM-DL* as a reference. We rebuilt it from scratch because the original
doesn't run end-to-end. Our version fixes its gaps and adds two things from our proposal:

| Gap in the reference repo | What we do |
|---|---|
| Preprocessing breaks on raw columns | Clean preprocessing; scaler fit on train only |
| Test set used for validation (data leakage) | Separate validation set; test set touched once |
| Trained models never saved | Every model saved to `saved_models/` |
| BiLSTM fed a length-1 "sequence" | Real time-ordered transaction windows |
| **No class-imbalance handling** | **SMOTE, random undersampling, class weighting (train only)** |
| **No explainability** | **SHAP and LIME** |

## Datasets

- **Credit card (main experiments), called "ULB":** Kaggle's *Credit Card Fraud Detection* dataset from the Machine
  Learning Group of ULB (Université Libre de Bruxelles). Real European card transactions from two days in September
  2013: 284,807 transactions, 492 frauds (0.17%), target column `Class`. Vaibhav
  preprocesses it and shares the processed files; you can download those instead of the raw data.
- **Digital wallet (extension, LightGBM only), called "PaySim":** Kaggle's synthetic mobile-money transactions,
  target column `isFraud`. **Only Vaibhav needs the raw file**; he preprocesses it too. See PLAN.md §4.

Neither is in this repo (both are over GitHub's 100 MB limit). See [`data/README.md`](data/README.md) to download them.

**Getting the processed data (most people):** you don't have to preprocess anything yourself. Download Vaibhav's
processed files (`.parquet`) from the team's shared Google Drive folder into your `data/processed/` folder, or
regenerate them with `python -m src.preprocessing`; both give identical files. Details: PLAN.md, "How the processed
data reaches everyone" and "How files reach each other".

**Shared Drive folder:** [Pipeline Files](https://drive.google.com/drive/folders/18XDcvcABah9IehfjgfthKedGCfD2GEao?usp=drive_link) (`processed/` and `saved_models/`)

## Pipeline

```
data/creditcard.csv
      │
      ▼
[1] src/preprocessing.py ──► data/processed/{train,val,test}.parquet     (Vaibhav)
      │
      ▼
[2] src/imbalance.py ──────► data/processed/train_<strategy>.parquet     (Siddarthan)
      │
      ├──────────────────────────────┐
      ▼                              ▼
[3] src/lightgbm_model/train.py   [4] src/bilstm_model/               (Tejas / Ishansh + Swati)
      │  saved_models/ + results/predictions/<model>_<strategy>.csv
      ├──────────────────────────────┤
      ▼                              ▼
[5] src/evaluation.py             [6] src/explainability.py             (Manya / Rajguru)
      results/metrics/ + results/figures/

Digital-wallet extension (Vaibhav preprocesses, Kanishq runs Tejas's script, Manya evaluates):
data/paysim.csv ─► src/paysim_preprocessing.py ─► src/lightgbm_model/train.py ─► evaluation + SHAP
```

The shared paths, the random seed, and the format of the files passed between modules are defined in
[`src/config.py`](src/config.py). **Import from there; don't hard-code paths.**

## Repository structure

```
cse543-fraud-detection/
├── data/
│   ├── README.md              # how to download the dataset
│   ├── creditcard.csv         # YOU add this locally (git-ignored)
│   ├── paysim.csv             # Vaibhav only (git-ignored)
│   └── processed/             # generated splits (git-ignored)
├── src/
│   ├── config.py              # shared paths, constants, file formats
│   ├── preprocessing.py       # [1] Vaibhav
│   ├── paysim_preprocessing.py# [1b] Vaibhav (digital-wallet extension)
│   ├── imbalance.py           # [2] Siddarthan
│   ├── lightgbm_model/train.py# [3] Tejas
│   ├── bilstm_model/
│   │   ├── sequences.py       # [4a] Ishansh (time-ordered windows, window-length study)
│   │   └── train.py           # [4b] Swati (BiLSTM model)
│   ├── evaluation.py          # [5] Manya
│   ├── explainability.py      # [6] Rajguru
│   ├── checks.py              # [7] Kanishq (checks every shared file)
│   └── run_all.py             # [8] Kanishq (runs the whole pipeline)
├── saved_models/              # trained models (git-ignored)
├── results/
│   ├── predictions/           # <model>_<strategy>.csv: row_id, y_true, y_score (test set)
│   │   └── val/               # same files for the validation set
│   ├── metrics/               # comparison tables
│   └── figures/               # ROC / PR curves, confusion matrices, SHAP/LIME plots
├── notebooks/                 # personal exploration (optional)
├── PLAN.md                    # implementation plan
├── requirements.txt
└── README.md
```

## Setup

Requires **Python 3.12**.

```bash
git clone https://github.com/ManyaJainrkm/cse543-fraud-detection.git
cd cse543-fraud-detection
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# then download data/creditcard.csv (see data/README.md)
```

> **Intel Mac users:** TensorFlow 2.21 only ships Apple Silicon wheels for macOS. Run the BiLSTM module on Google Colab.

## How to run

Run every step **from the repository root**, in order:

```bash
python -m src.preprocessing
python -m src.paysim_preprocessing     # only if you have data/paysim.csv (Vaibhav)
python -m src.imbalance
python -m src.lightgbm_model.train
python -m src.lightgbm_model.train --dataset paysim   # digital-wallet experiment (Kanishq)
python -m src.bilstm_model.sequences   # window-length study (optional once k is chosen)
python -m src.bilstm_model.train
python -m src.evaluation
python -m src.explainability
```

Or run everything in order with `python -m src.run_all`. Run `python -m src.checks` before opening a PR and after
downloading files from Drive.

## Live demo

An interactive browser demo of the whole pipeline, used in the final presentation: the data, the imbalance
strategies, both models scoring transactions, a live alert monitor, the threshold trade-off, SHAP explanations and
the integrity checks. Every reported number in it is computed from the committed predictions.

**Public link (temporary):** https://curve-brass-buzz-oil.trycloudflare.com. It is served from Manya's laptop
through a Cloudflare quick tunnel, so it works only while that demo is running, and the address changes each time
the tunnel restarts.

```bash
pip install streamlit plotly
demo/run_demo.sh          # then open http://localhost:8501
```

See [demo/README.md](demo/README.md) for what each tab shows, who presents it, and where its numbers come from.

## Work division

| Member | Role | Module | Deliverable |
|---|---|---|---|
| **Vaibhav** | Data & Preprocessing (both datasets) | `src/preprocessing.py`, `src/paysim_preprocessing.py` | Preprocesses the credit card (ULB) dataset and the PaySim dataset: scaling with the scaler fit on train only, ONE stratified train/validation/test split per dataset, saved to `data/processed/`. Uploads the processed files to the shared Google Drive folder so teammates can download them. Fixes the repo's broken preprocessing. |
| **Siddarthan** | Class Imbalance Handling | `src/imbalance.py` | Implements and compares SMOTE, random undersampling, and class weighting on the **training set only**. Balanced training sets plus a short comparison of which method works best. |
| **Tejas** | LightGBM Model | `src/lightgbm_model/train.py` | Builds and trains LightGBM with each imbalance strategy, tuning and early-stopping on the **validation set**; saves the trained model; writes validation and test predictions to the shared results format. Takes the dataset as a setting so it also runs on PaySim. |
| **Ishansh** | BiLSTM Sequence Pipeline (Time Series) | `src/bilstm_model/sequences.py` | Builds past-only windows of time-ordered transactions and runs the window-length study (k = 5, 10, 20) on validation to pick k. |
| **Swati** | BiLSTM Model | `src/bilstm_model/train.py` | Builds and tunes the BiLSTM on Ishansh's windows (not length-1 reshapes), using class weighting for imbalance; saves the trained model; writes validation and test predictions. |
| **Manya** | Evaluation & Comparison | `src/evaluation.py` | Precision, Recall, F1, ROC-AUC, PR-AUC, and confusion matrices for both models on the identical test set (threshold chosen on validation); comparison tables and charts for the report. Owns the shared results format. Also scores the PaySim predictions. Group lead. |
| **Rajguru** | Explainability (SHAP / LIME) | `src/explainability.py` | SHAP on LightGBM, SHAP or LIME on the BiLSTM; feature-importance plots and a short interpretation. LightGBM SHAP function takes the model and data as inputs so it can be reused on PaySim. |
| **Kanishq** | Integration & Digital-Wallet Experiment | `src/checks.py`, `src/run_all.py` | Checks the environment installs on Python 3.12; writes the checks everyone runs on shared files and the one-command pipeline run; runs the PaySim LightGBM experiment and makes its SHAP plot. |

### Order of work

1. **First: Vaibhav, Siddarthan.** Everyone depends on these handoffs; aim for mid-week.
2. **Then: Tejas, Swati, Ishansh.** Ishansh (windows) and Swati (model) can both start now; agree on the input shape early.
3. **Any time: Kanishq.** Environment check and `src/checks.py` now; PaySim run once Tejas's script supports `--dataset paysim`.
4. **Last: Manya, Rajguru.** Early in the week, Manya fixes the results format and Rajguru sets up SHAP/LIME on a toy model.

## Team rules

- **Never commit** `creditcard.csv`, `paysim.csv`, anything in `data/processed/`, or model files. `.gitignore` handles this; don't force-add them.
- **Work in your own module.** Changes to `src/config.py`, `requirements.txt`, or this README: tell the group first.
- **Work on your own branch and open a PR into `main`.** Never push directly to `main`.
- Keep the repo **private**.

### Branches

| Member | Branch |
|---|---|
| Vaibhav | `vaibhav-preprocessing` |
| Siddarthan | `siddarthan-imbalance` |
| Tejas | `tejas-lightgbm` |
| Ishansh | `ishansh-sequences` |
| Swati | `swati-bilstm` |
| Manya | `manya-evaluation` |
| Rajguru | `rajguru-explainability` |
| Kanishq | `kanishq-integration` |

### Daily git workflow

First time only:

```bash
git fetch origin
git switch <your-branch>
```

Every time:

```bash
git pull origin main         # before you start working
# ... edit your module ...
git add src/<your_file>.py
git commit -m "preprocessing: add stratified split"
git push origin <your-branch>
```

When your part is ready, open a PR from your branch into `main` on GitHub.
