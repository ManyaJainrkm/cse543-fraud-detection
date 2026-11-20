# Live demo

An interactive web app (Streamlit) that shows the whole pipeline working: the data, the imbalance
strategies, both models scoring transactions, a live alert monitor, the threshold trade-off, SHAP
explanations and the integrity checks. It runs locally in the browser and is used for the
implementation demonstration in the final presentation.

## Run it

```bash
demo/run_demo.sh
```

Then open http://localhost:8501. The first start takes about 20 seconds; after that every tab responds
instantly.

### Public link

Current link (temporary): https://curve-brass-buzz-oil.trycloudflare.com

To share the running demo outside your laptop, open a Cloudflare quick tunnel in a second terminal:

```bash
cloudflared tunnel --url http://localhost:8501
```

It prints a `https://<random words>.trycloudflare.com` address; no account is needed. The link works only while the
demo and the tunnel keep running on that laptop, and each restart gives a new address, so update the link above
when it changes.

`run_demo.sh` uses the Python environment in `~/.venvs/cse543-demo` if it exists, otherwise the
project's `.venv`. Besides `requirements.txt`, the demo needs two packages:

```bash
pip install streamlit plotly
```

If the data bundle is missing, the script builds it first (about a minute; needs `creditcard.csv`
in `data/` or in `~/Downloads`). The bundle goes in `~/.cse543-demo/data`, outside the repo, so
iCloud or other folder sync can't offload it before a presentation. To keep it somewhere else, set
`DEMO_DATA` to that folder.

## Where the numbers come from

The demo reads only the small data bundle (about 57 MB), built by `demo/build_demo_data.py`:

| Source | Used for | How it is checked |
|---|---|---|
| `creditcard.csv`, split and scaled exactly as `src/preprocessing.py` does (seed 42, 60/20/20, scaler fitted on train) | Data tab, sequence windows, live scoring | The rebuilt test set has the same 56,962 `row_id`s and labels as every committed predictions file; the build stops if not |
| Committed test predictions in `results/predictions/` (read from git) | Live monitor, threshold explorer, LightGBM vs BiLSTM, verification | Reproduces the reported confusion matrices exactly, e.g. LightGBM 82 of 98 frauds with 8 false alarms, BiLSTM 81 with 20 |
| Committed metrics in `results/metrics/` | PR-AUC bars, imbalance comparison, window-length study, BiLSTM training curves and SHAP per time step, PaySim results | Copied unchanged |
| One LightGBM retrained with the selected configuration (15 leaves, learning rate 0.1, class weighting) | "Score a transaction live" and the live SHAP explanations | Threshold chosen on validation with the same rule as `src/evaluation.py`; test PR-AUC 0.879 vs 0.886 reported, 82 frauds caught with 7 false alarms |

The live model differs slightly from the reported one because class-weighted LightGBM depends on the
machine it is trained on (report Section 5.11.5). Every reported number in the demo is computed from
the committed predictions, not from the live model.

## Tabs and presenters

| Tab | Presenter | What to show |
|---|---|---|
| 1 · Data | Vaibhav | 284,807 transactions, 492 frauds (0.173%); the shared split; fraud rate by hour, amount by class |
| 2 · Imbalance | Siddarthan | Click through the four strategies; at a fixed 0.5 threshold undersampling keeps 6% precision |
| 3 · LightGBM | Tejas | Test PR-AUC per strategy; score a random fraud, a legitimate transaction and a hard case live |
| 4 · Sequences | Ishansh | The 21 x 30 window behind a fraud; the window-length study (k = 20) |
| 5 · BiLSTM | Swati | Architecture, training curves, which of the 98 frauds each model caught |
| 6 · Live monitor | Manya | Press Start: the test set replays in time order and alerts appear in the queue |
| 7 · Threshold | Manya | Move the slider; press "Use validation threshold" to return to the chosen one |
| 8 · Why flagged? | Rajguru | SHAP waterfall for a caught fraud, a missed fraud and a false alarm; BiLSTM weight per time step |
| 9 · Verification | Kanishq | Press "Run checks": split counts, overlaps, score ranges, reported results reproduced; PaySim results |

## Files

- `app.py`: the app
- `build_demo_data.py`: builds the data bundle (in `$DEMO_DATA`, or `demo/data/` if that isn't set)
- `run_demo.sh`: starts the app (builds the data first if needed)
- `.streamlit/config.toml`: colors and port
