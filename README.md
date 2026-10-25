# Detecting Credit Card and Digital Wallet Fraud Using LightGBM and BiLSTM Models

**CSE 543: Information Assurance & Security, Group 4**

We compare two models for fraud detection on the same dataset and the same train/validation/test split:
**LightGBM** (gradient-boosted trees) and a **BiLSTM** (deep learning on transaction sequences).

📋 **Full implementation plan, methodology decisions, and work division: [`PLAN.md`](PLAN.md)**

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

## Dataset

Kaggle **ULB Credit Card Fraud** dataset: 284,807 transactions, 492 frauds (0.17%), target column `Class`.
It's **not in this repo** (≈150 MB, over GitHub's 100 MB limit). See [`data/README.md`](data/README.md) to download it.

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
[3] src/lightgbm_model/train.py   [4] src/bilstm_model/train.py         (Tejas / Swati)
      │  saved_models/ + results/predictions/<model>_<strategy>.csv
      ├──────────────────────────────┤
      ▼                              ▼
[5] src/evaluation.py             [6] src/explainability.py             (Manya / Rajguru)
      results/metrics/ + results/figures/
```

The shared paths, the random seed, and the format of the files passed between modules are defined in
[`src/config.py`](src/config.py). **Import from there; don't hard-code paths.**

## Repository structure

```
cse543-fraud-detection/
├── data/
│   ├── README.md              # how to download the dataset
│   ├── creditcard.csv         # YOU add this locally (git-ignored)
│   └── processed/             # generated splits (git-ignored)
├── src/
│   ├── config.py              # shared paths, constants, file formats
│   ├── preprocessing.py       # [1] Vaibhav
│   ├── imbalance.py           # [2] Siddarthan
│   ├── lightgbm_model/train.py# [3] Tejas
│   ├── bilstm_model/train.py  # [4] Swati
│   ├── evaluation.py          # [5] Manya
│   └── explainability.py      # [6] Rajguru
├── saved_models/              # trained models (git-ignored)
├── results/
│   ├── predictions/           # <model>_<strategy>.csv: row_id, y_true, y_score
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
python -m src.imbalance
python -m src.lightgbm_model.train
python -m src.bilstm_model.train
python -m src.evaluation
python -m src.explainability
```

## Work division

| Member | Role | Module | Deliverable |
|---|---|---|---|
| **Vaibhav** | Data & Preprocessing | `src/preprocessing.py` | Loads the ULB dataset, scales `Time` and `Amount` (V1–V28 are already PCA-transformed), scaler fit on train only, creates ONE stratified train/validation/test split saved to `data/processed/` so everyone uses the identical split. Fixes the repo's broken preprocessing. |
| **Siddarthan** | Class Imbalance Handling | `src/imbalance.py` | Implements and compares SMOTE, random undersampling, and class weighting on the **training set only**. Balanced training sets plus a short comparison of which method works best. |
| **Tejas** | LightGBM Model | `src/lightgbm_model/train.py` | Builds and trains LightGBM with each imbalance strategy, tuning and early-stopping on the **validation set**; saves the trained model; writes test-set predictions to the shared results format. |
| **Swati** | BiLSTM Model | `src/bilstm_model/train.py` | Builds a BiLSTM on past-only windows of time-ordered transactions (not length-1 reshapes), using class weighting for imbalance; saves the trained model; writes test-set predictions. |
| **Manya** | Evaluation & Comparison | `src/evaluation.py` | Precision, Recall, F1, ROC-AUC, PR-AUC, and confusion matrices for both models on the identical test set (threshold chosen on validation); comparison tables and charts for the report. Owns the shared results format. |
| **Rajguru** | Explainability (SHAP / LIME) | `src/explainability.py` | SHAP on LightGBM, SHAP or LIME on the BiLSTM; feature-importance plots and a short interpretation. |

### Order of work

1. **First: Vaibhav, Siddarthan.** Everyone depends on these handoffs; aim for mid-week.
2. **Then: Tejas, Swati.** Swati should start designing the sequence approach now.
3. **Last: Manya, Rajguru.** Early in the week, Manya fixes the results format and Rajguru sets up SHAP/LIME on a toy model.

## Team rules

- **Never commit** `creditcard.csv`, anything in `data/processed/`, or model files. `.gitignore` handles this; don't force-add them.
- **Work in your own module.** Changes to `src/config.py`, `requirements.txt`, or this README: tell the group first.
- **Pull before you start, push when you're done** (see below).
- Keep the repo **private**.

### Daily git workflow

```bash
git pull                     # before you start working
# ... edit your module ...
git add src/<your_file>.py
git commit -m "preprocessing: add stratified split"
git pull --rebase            # pick up teammates' work before pushing
git push
```
