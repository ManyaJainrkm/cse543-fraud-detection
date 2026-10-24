# Data

The dataset is **not** in this repository (it is ~150 MB, over GitHub's 100 MB limit, and is listed in `.gitignore`).

## Download it yourself

1. Go to Kaggle: **"Credit Card Fraud Detection"** by the Machine Learning Group, ULB
   (https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). You need a free Kaggle account.
2. Download and unzip it.
3. Put the file here, named exactly:

```
data/creditcard.csv
```

Sanity check: 284,807 rows, 31 columns (`Time`, `V1`–`V28`, `Amount`, `Class`), 492 rows with `Class == 1`.

## What goes in `data/processed/`

Written by `src/preprocessing.py` (Vaibhav) and `src/imbalance.py` (Siddarthan). Everything in it is git-ignored,
so each person regenerates it locally by running the pipeline. Because the split uses a fixed `RANDOM_STATE`
(see `src/config.py`), everyone gets the identical split.
