# Data

Neither dataset is in this repository. Both are over GitHub's 100 MB limit and are listed in `.gitignore`.

**Most people don't need to download anything from Kaggle.** Get the processed files from the shared Drive folder
instead (see "How files reach each other" in `PLAN.md`).

## Credit card dataset ("ULB")

Only needed if you want to regenerate the processed files yourself.

1. Go to Kaggle: **"Credit Card Fraud Detection"** by the Machine Learning Group, ULB
   (https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). You need a free Kaggle account.
2. Download and unzip it.
3. Put the file here, named exactly:

```
data/creditcard.csv
```

Sanity check: 284,807 rows, 31 columns (`Time`, `V1`–`V28`, `Amount`, `Class`), 492 rows with `Class == 1`.

## Digital-wallet dataset ("PaySim")

Vaibhav only.

1. Go to Kaggle: **"Synthetic Financial Datasets For Fraud Detection"**
   (https://www.kaggle.com/datasets/ealaxi/paysim1).
2. Download and unzip it.
3. Put the file here, named exactly:

```
data/paysim.csv
```

## What goes in `data/processed/`

Written by `src/preprocessing.py` and `src/paysim_preprocessing.py` (Vaibhav) and `src/imbalance.py` (Siddarthan).
Everything in it is git-ignored. Download these files from the shared Drive folder, or regenerate them by running the
pipeline. Because the split uses a fixed `RANDOM_STATE` (see `src/config.py`), both ways give the identical split.
