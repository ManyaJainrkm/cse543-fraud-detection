"""
Live demo of the CSE 543 Group 4 fraud detection project.

Run:  demo/run_demo.sh      (or: cd demo && streamlit run app.py)
Data: demo/data/, built by demo/build_demo_data.py. Every reported number shown here is computed
from the committed test predictions; live scoring and SHAP use a LightGBM retrained with the
selected configuration.
"""

import json
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st
from sklearn.metrics import average_precision_score, precision_recall_curve

DATA = Path(os.environ.get("DEMO_DATA") or Path(__file__).resolve().parent / "data")
RED, TEAL, NAVY, AMBER, GREY = "#E63946", "#2A9D8F", "#14213D", "#F4A261", "#8D99AE"
EXPECTED = {"train": (170_883, 295), "val": (56_962, 99), "test": (56_962, 98)}   # counts Vaibhav posted
MODELS = {
    "LightGBM, class weighting": "lgbm_class_weight",
    "LightGBM, SMOTE": "lgbm_smote",
    "LightGBM, no resampling": "lgbm_none",
    "LightGBM, undersampling": "lgbm_undersample",
    "BiLSTM, class weighting": "bilstm_class_weight",
}
K = 20  # window length chosen on validation

st.set_page_config(page_title="Fraud Detection Demo", page_icon=":material/shield:", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 1.6rem; padding-bottom: 1rem;}
div[data-testid="stMetric"] {background: #F4F6F9; border-radius: 12px; padding: 12px 16px;}
div[data-testid="stMetricValue"] {font-size: 1.9rem;}
button[data-baseweb="tab"] p {font-size: 1.02rem; font-weight: 600;}
.owner {color: #8D99AE; font-size: 0.95rem; margin-top: -0.6rem; margin-bottom: 0.8rem;}
.verdict {border-radius: 8px; padding: 14px 18px; font-size: 1.15rem; font-weight: 700; letter-spacing: 0.04em;
         border: 1px solid; border-left-width: 6px;}
.tag {display: inline-block; border-radius: 4px; padding: 1px 8px; font-size: 0.8rem; font-weight: 700;
     letter-spacing: 0.03em;}
.tag.red {background: #FDECEE; color: #B5222E;}
.tag.amber {background: #FEF3E8; color: #A65A12;}
.tag.teal {background: #E6F4F1; color: #1B6B61;}
.tag.grey {background: #EEF0F3; color: #5C677D;}
table.grid {width: 100%; border-collapse: collapse; font-size: 0.93rem;}
table.grid th {text-align: left; color: #8D99AE; font-weight: 600; padding: 6px 10px; border-bottom: 2px solid #E9ECEF;}
table.grid td {padding: 7px 10px; border-bottom: 1px solid #F0F2F5; color: #14213D;}
table.grid tr.section td {font-weight: 700; color: #5C677D; background: #F7F8FA; padding-top: 9px;}
table.grid td.num {font-variant-numeric: tabular-nums; white-space: nowrap;}
.tag {white-space: nowrap;}
.flow {display: flex; gap: 10px; align-items: center; flex-wrap: wrap; margin: 4px 0 14px 0;}
.flow div.box {background: #F4F6F9; border-radius: 10px; padding: 10px 14px; font-weight: 600; color: #14213D;}
.flow span {color: #8D99AE; font-size: 1.3rem;}
</style>""", unsafe_allow_html=True)


# ---------------------------------------------------------------- data
@st.cache_data
def load():
    stream = pd.read_parquet(DATA / "stream.parquet")
    scores = pd.read_parquet(DATA / "test_scores.parquet")
    test = stream[stream["split"] == "test"].merge(scores, on="row_id").sort_values(["Time_raw", "row_id"])
    test = test.reset_index(drop=True)
    meta = json.loads((DATA / "meta.json").read_text())
    comparison = pd.read_csv(DATA / "comparison.csv")
    comparison["key"] = np.where(comparison["model"] == "bilstm", "bilstm_", "lgbm_") + comparison["strategy"]
    return stream, test, meta, comparison


@st.cache_resource
def load_model():
    model = joblib.load(DATA / "lightgbm_class_weight.joblib")
    return model, shap.TreeExplainer(model)


stream, test, meta, comparison = load()
model, explainer = load_model()
FEATURES = meta["features"]
THRESHOLDS = dict(zip(comparison["key"], comparison["threshold"]))
THRESHOLD_PR_AUC = dict(zip(comparison["key"], comparison["pr_auc"]))
LIVE_THRESHOLD = meta["live_model"]["threshold"]
STREAM_POS = pd.Series(stream.index, index=stream["row_id"])


def clock(seconds: float) -> str:
    day, rest = divmod(int(seconds), 86_400)
    return f"Day {day + 1}, {rest // 3600:02d}:{rest % 3600 // 60:02d}"


def shap_row(x: pd.DataFrame):
    values = explainer.shap_values(x)
    values = values[1] if isinstance(values, list) else values
    values = values[..., 1] if values.ndim == 3 else values
    base = explainer.expected_value
    base = float(np.ravel(base)[-1])
    return values[0], base


def style(fig, height=330):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor="white",
                      font=dict(size=14, color=NAVY),
                      legend=dict(orientation="h", yanchor="top", y=-0.18, x=0))
    fig.update_xaxes(gridcolor="#E9ECEF")
    fig.update_yaxes(gridcolor="#E9ECEF")
    return fig


def owner(text: str):
    st.markdown(f"<div class='owner'>{text}</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------- header
st.title("Payment Fraud Detection: Live Demo")
st.caption("CSE 543 Information Assurance · Group 4 · ULB credit card data (284,807 transactions) "
           "and PaySim digital-wallet data · LightGBM and BiLSTM with SHAP explanations")

tabs = st.tabs(["1 · Data", "2 · Imbalance", "3 · LightGBM", "4 · Sequences", "5 · BiLSTM",
                "6 · Live monitor", "7 · Threshold", "8 · Why flagged?", "9 · Verification"])

# ---------------------------------------------------------------- 1 data
with tabs[0]:
    owner("Presented by Vaibhav · module: data and preprocessing (src/preprocessing.py)")
    frauds = int(stream["Class"].sum())
    c = st.columns(4)
    c[0].metric("Transactions", f"{len(stream):,}", help="Two days of European card transactions, Sept 2013")
    c[1].metric("Frauds", f"{frauds:,}")
    c[2].metric("Fraud rate", f"{frauds / len(stream):.3%}")
    c[3].metric("Legitimate per fraud", f"1 in {round(len(stream) / frauds):,}")

    left, right = st.columns([1, 1.25])
    with left:
        st.subheader("One shared split for every model")
        rows = []
        for name in ["train", "val", "test"]:
            part = stream[stream["split"] == name]
            rows.append({"Split": {"train": "Train (60%)", "val": "Validation (20%)", "test": "Test (20%)"}[name],
                         "Transactions": f"{len(part):,}", "Frauds": int(part["Class"].sum()),
                         "Fraud rate": f"{part['Class'].mean():.3%}"})
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.markdown("- Stratified split, `random_state = 42`\n"
                    "- Scaler fitted on **train only** (no test leakage)\n"
                    "- Each row keeps its `row_id`, so every result is traceable")
    with right:
        view = st.segmented_control("Explore", ["Fraud rate by hour", "Amount by class"],
                                    default="Fraud rate by hour", key="data_view")
        if view == "Amount by class":
            fig = go.Figure()
            for label, color, name in [(0, TEAL, "Legitimate"), (1, RED, "Fraud")]:
                amounts = stream.loc[stream["Class"] == label, "Amount_raw"]
                fig.add_trace(go.Box(x=amounts.clip(lower=0.5), name=name, marker_color=color, orientation="h",
                                     boxpoints=False))
            fig.update_xaxes(type="log", title="Amount (EUR, log scale)")
            st.plotly_chart(style(fig.update_layout(showlegend=False, title="Transaction amount")), key="amount")
        else:
            hours = (stream["Time_raw"] // 3600 % 24).astype(int)
            rate = stream.groupby(hours)["Class"].mean() * 100
            fig = go.Figure(go.Bar(x=rate.index, y=rate.values, marker_color=[RED if v > 0.5 else NAVY for v in rate]))
            fig.update_layout(title="Fraud rate by hour of day (%)")
            fig.update_xaxes(title="Hour since start of each day", dtick=2)
            st.plotly_chart(style(fig), key="hourly")
            st.caption("At night there are few transactions, so a larger share of them is fraud.")

# ---------------------------------------------------------------- 2 imbalance
with tabs[1]:
    owner("Presented by Siddarthan · module: class-imbalance handling (src/imbalance.py)")
    train_legit, train_fraud = 170_883 - 295, 295
    strategy = st.segmented_control("Strategy applied to the training set",
                                    ["No resampling", "SMOTE", "Random undersampling", "Class weighting"],
                                    default="SMOTE", key="imb")
    counts = {"No resampling": (train_legit, train_fraud, "Model sees 1 fraud for every 578 legitimate rows."),
              "SMOTE": (train_legit, train_legit, "Synthetic frauds are interpolated until both classes are equal."),
              "Random undersampling": (train_fraud, train_fraud,
                                       "Legitimate rows are thrown away: only 590 training rows remain."),
              "Class weighting": (train_legit * 0.5009, train_fraud * 289.63,
                                  "No rows change; each fraud counts 289.6x and each legitimate row 0.50x.")}
    legit, fraud, note = counts[strategy or "SMOTE"]
    left, right = st.columns(2)
    with left:
        fig = go.Figure(go.Bar(x=["Legitimate", "Fraud"], y=[legit, fraud], marker_color=[TEAL, RED],
                               text=[f"{legit:,.0f}", f"{fraud:,.0f}"], textposition="outside"))
        title = "Effective weight in training" if strategy == "Class weighting" else "Training rows"
        fig.update_layout(title=title, yaxis_range=[0, max(legit, fraud) * 1.2])
        st.plotly_chart(style(fig), key="imb_counts")
        st.info(note)
    with right:
        imb = pd.read_csv(DATA / "imbalance_comparison.csv")
        imb = imb[imb["model"] == "lightgbm"].set_index("strategy").loc[["none", "smote", "undersample", "class_weight"]]
        names = ["No resampling", "SMOTE", "Undersampling", "Class weighting"]
        fig = go.Figure([go.Bar(name="Precision at 0.5", x=names, y=imb["precision_at_0.5"], marker_color=NAVY,
                                text=[f"{v:.0%}" for v in imb["precision_at_0.5"]], textposition="outside"),
                         go.Bar(name="Recall at 0.5", x=names, y=imb["recall_at_0.5"], marker_color=AMBER,
                                text=[f"{v:.0%}" for v in imb["recall_at_0.5"]], textposition="outside")])
        fig.update_layout(title="LightGBM on validation with a fixed 0.5 threshold", yaxis_range=[0, 1.15])
        st.plotly_chart(style(fig), key="imb_prec")
        st.warning("Rebalancing shifts the scores: at a fixed 0.5 cut-off, undersampling keeps only **6% precision**. "
                   "The threshold matters more than the strategy, so we choose it on validation.")

# ---------------------------------------------------------------- 3 lightgbm
with tabs[2]:
    owner("Presented by Tejas · module: LightGBM model (src/lightgbm_model/train.py)")
    left, right = st.columns([1, 1.15])
    with left:
        lgbm = comparison[comparison["model"] == "lightgbm"].copy()
        lgbm["label"] = lgbm["strategy"].map({"class_weight": "Class weighting", "smote": "SMOTE",
                                              "none": "No resampling", "undersample": "Undersampling"})
        lgbm = lgbm.sort_values("pr_auc")
        fig = go.Figure(go.Bar(y=lgbm["label"], x=lgbm["pr_auc"], orientation="h",
                               marker_color=[RED if s == "class_weight" else GREY for s in lgbm["strategy"]],
                               error_x=dict(type="data", symmetric=False,
                                            array=lgbm["pr_auc_ci_high"] - lgbm["pr_auc"],
                                            arrayminus=lgbm["pr_auc"] - lgbm["pr_auc_ci_low"], color=NAVY),
                               text=[f"{v:.4f}" for v in lgbm["pr_auc"]], textposition="inside",
                               insidetextanchor="start", textfont=dict(color="white", size=15)))
        fig.update_layout(title="Test PR-AUC with 95% bootstrap interval")
        fig.update_xaxes(range=[0, 1])
        st.plotly_chart(style(fig, 300), key="lgbm_prauc")
        st.markdown("**Tuning:** 12 configurations per strategy (leaves, learning rate, min. child samples), "
                    "up to 2,000 trees, early stopping on **validation** PR-AUC. "
                    "**Selected:** 15 leaves, learning rate 0.1, `scale_pos_weight` of about 578.")
    with right:
        st.subheader("Score a transaction live")
        pick = st.segmented_control("Pick a test transaction", ["Random fraud", "Random legitimate", "Hard case"],
                                    default=None, key="pick")
        rng = np.random.default_rng()
        if pick or "scored" not in st.session_state:
            pool = {"Random fraud": test[test["Class"] == 1],
                    "Random legitimate": test[test["Class"] == 0],
                    "Hard case": test[(test["Class"] == 1) & (test["lgbm_class_weight"] < THRESHOLDS["lgbm_class_weight"])],
                    None: test[test["Class"] == 1]}[pick]
            st.session_state["scored"] = int(pool.iloc[rng.integers(len(pool))]["row_id"])
        row = test[test["row_id"] == st.session_state["scored"]].iloc[0]
        started = time.perf_counter()
        score = float(model.predict_proba(row[FEATURES].to_frame().T.astype(float))[:, 1][0])
        elapsed = (time.perf_counter() - started) * 1000
        alert = score >= LIVE_THRESHOLD
        a, b = st.columns([1, 1])
        with a:
            fig = go.Figure(go.Indicator(mode="gauge+number", value=score * 100, number={"suffix": "%"},
                                         title={"text": "Fraud probability"},
                                         gauge={"axis": {"range": [0, 100]}, "bar": {"color": RED if alert else TEAL},
                                                "threshold": {"line": {"color": NAVY, "width": 4},
                                                              "value": LIVE_THRESHOLD * 100}}))
            st.plotly_chart(style(fig, 250), key="gauge")
        with b:
            look = ("#B5222E", "#FDECEE", "DECLINE AND ALERT") if alert else ("#1B6B61", "#E6F4F1", "APPROVE")
            st.markdown(f"<div class='verdict' style='color:{look[0]}; background:{look[1]}; border-color:{look[0]}'>"
                        f"{look[2]}</div>", unsafe_allow_html=True)
            st.write("")
            actual = "<span class='tag red'>FRAUD</span>" if row["Class"] == 1 else "<span class='tag teal'>LEGITIMATE</span>"
            st.markdown(f"<table class='grid'>"
                        f"<tr><td>Transaction</td><td class='num'>row_id {int(row['row_id'])}</td></tr>"
                        f"<tr><td>Time</td><td class='num'>{clock(row['Time_raw'])}</td></tr>"
                        f"<tr><td>Amount</td><td class='num'>€{row['Amount_raw']:,.2f}</td></tr>"
                        f"<tr><td>Actual label</td><td>{actual}</td></tr>"
                        f"<tr><td>Scoring time</td><td class='num'>{elapsed:.1f} ms</td></tr>"
                        f"<tr><td>Threshold</td><td class='num'>{LIVE_THRESHOLD:.3f} (chosen on validation)</td></tr>"
                        f"</table>", unsafe_allow_html=True)
        st.caption(f"Live scoring uses the selected configuration retrained on this laptop "
                   f"({meta['live_model']['trees']} trees, test PR-AUC {meta['live_model']['test_pr_auc']:.3f}); "
                   f"the reported model ({THRESHOLD_PR_AUC['lgbm_class_weight']:.4f}) was trained on another "
                   f"machine, see report Section 5.11.5.")

# ---------------------------------------------------------------- 4 sequences
with tabs[3]:
    owner("Presented by Ishansh · module: BiLSTM sequence windows (src/bilstm_model/sequences.py)")
    left, right = st.columns([1.5, 1])
    fraud_ids = test.loc[test["Class"] == 1, "row_id"].tolist()
    with left:
        chosen = st.selectbox("Test transaction (frauds listed)", fraud_ids, index=10,
                              format_func=lambda r: f"row_id {r} · €{test.loc[test.row_id == r, 'Amount_raw'].iloc[0]:,.2f}",
                              key="seq_pick")
        pos = int(STREAM_POS[chosen])
        start = max(0, pos - K)
        window = stream.iloc[start:pos + 1]
        z = window[FEATURES].to_numpy()
        if len(window) < K + 1:
            z = np.vstack([np.zeros((K + 1 - len(window), len(FEATURES))), z])
        labels = [f"t-{K - i}" if i < K else "now" for i in range(K + 1)]
        fig = go.Figure(go.Heatmap(z=np.clip(z, -5, 5).T, x=labels, y=FEATURES, colorscale="RdBu_r", zmid=0,
                                   colorbar=dict(title="scaled")))
        fig.add_vrect(x0=K - 0.5, x1=K + 0.5, line=dict(color=RED, width=3))
        fig.update_layout(title=f"The BiLSTM's input: the past {K} transactions + this one (21 x 30)")
        st.plotly_chart(style(fig, 470), key="window")
    with right:
        st.subheader("Past-only windows")
        st.markdown("- All 284,807 transactions sorted by time\n"
                    "- Window = previous **20** transactions + the current one\n"
                    "- Label = the **last** transaction, so no future information\n"
                    "- First 20 transactions zero-padded: every row gets one window")
        mix = window["split"].iloc[:-1].value_counts()
        st.caption("Context rows in this window by split: " +
                   ", ".join(f"{n} {s}" for s, n in mix.items()) +
                   ". No card ID exists, so context comes from other cardholders (a known limitation).")
        study = pd.read_csv(DATA / "window_length_study.csv")
        fig = go.Figure(go.Bar(x=[f"k = {k}" for k in study["k"]], y=study["val_pr_auc"],
                               marker_color=[RED if k == K else GREY for k in study["k"]],
                               text=[f"{v:.3f}" for v in study["val_pr_auc"]], textposition="outside"))
        fig.update_layout(title="Window-length study (validation PR-AUC)", yaxis_range=[0, 0.9])
        st.plotly_chart(style(fig, 260), key="study")

# ---------------------------------------------------------------- 5 bilstm
with tabs[4]:
    owner("Presented by Swati · module: BiLSTM model (src/bilstm_model/train.py)")
    st.markdown("<div class='flow'><div class='box'>Window 21 x 30</div><span>→</span>"
                "<div class='box'>BiLSTM, 64 + 64 units</div><span>→</span>"
                "<div class='box'>Dropout 0.3</div><span>→</span>"
                "<div class='box'>Sigmoid → fraud probability</div></div>", unsafe_allow_html=True)
    left, right = st.columns(2)
    with left:
        hist = json.loads((DATA / f"bilstm_history_k{K}.json").read_text())
        epochs = list(range(1, len(hist["loss"]) + 1))
        best = int(np.argmin(hist["val_loss"])) + 1   # early stopping on validation loss, best weights restored
        fig = go.Figure([go.Scatter(x=epochs, y=hist["loss"], name="Training loss", line=dict(color=GREY, width=3)),
                         go.Scatter(x=epochs, y=hist["val_loss"], name="Validation loss", line=dict(color=RED, width=3))])
        fig.add_vline(x=best, line=dict(color=NAVY, dash="dash"),
                      annotation_text=f"best: epoch {best}", annotation_position="top left")
        fig.update_layout(title="Training with class weights and early stopping (patience 3)")
        fig.update_xaxes(title="Epoch", range=[0.5, len(epochs) + 0.5])
        st.plotly_chart(style(fig), key="hist")
    with right:
        y = test["Class"] == 1
        l_hit = test["lgbm_class_weight"] >= THRESHOLDS["lgbm_class_weight"]
        b_hit = test["bilstm_class_weight"] >= THRESHOLDS["bilstm_class_weight"]
        cats = {"Caught by both": int((y & l_hit & b_hit).sum()), "LightGBM only": int((y & l_hit & ~b_hit).sum()),
                "BiLSTM only": int((y & ~l_hit & b_hit).sum()), "Missed by both": int((y & ~l_hit & ~b_hit).sum())}
        fig = go.Figure(go.Bar(x=list(cats), y=list(cats.values()), text=list(cats.values()), textposition="outside",
                               marker_color=[NAVY, AMBER, TEAL, RED]))
        fig.update_layout(title="The 98 test frauds: who caught them?", yaxis_range=[0, 95])
        st.plotly_chart(style(fig), key="overlap")
        c = st.columns(3)
        gap = THRESHOLD_PR_AUC["bilstm_class_weight"] - THRESHOLD_PR_AUC["lgbm_class_weight"]
        c[0].metric("Test PR-AUC", f"{THRESHOLD_PR_AUC['bilstm_class_weight']:.4f}",
                    delta=f"{gap:.3f} vs LightGBM", delta_color="normal")
        c[1].metric("Frauds caught", f"{int((y & b_hit).sum())} / 98")
        c[2].metric("False alarms", f"{int((~y & b_hit).sum())}", delta=f"+{int((~y & b_hit).sum()) - int((~y & l_hit).sum())} vs LightGBM",
                    delta_color="inverse")

# ---------------------------------------------------------------- 6 live monitor
with tabs[5]:
    owner("Presented by Manya · module: evaluation (src/evaluation.py) · the 56,962 held-out test transactions "
          "replayed in time order, with each model's scores from the evaluation")
    ctl = st.columns([1.4, 1, 1, 1, 2])
    monitor_model = ctl[0].selectbox("Model", ["LightGBM, class weighting", "BiLSTM, class weighting"], key="mon_model")
    speed = ctl[4].select_slider("Speed (transactions per second)", [200, 600, 1500, 4000], value=1500, key="speed")
    state = st.session_state
    state.setdefault("pos", 0)
    state.setdefault("running", False)
    if ctl[1].button("Start", type="primary", width="stretch"):
        state.running = True
    if ctl[2].button("Pause", width="stretch"):
        state.running = False
    if ctl[3].button("Reset", width="stretch"):
        state.running, state.pos = False, 0

    @st.fragment(run_every=0.5 if state.running else None)
    def monitor():
        key = MODELS[monitor_model]
        threshold = THRESHOLDS[key]
        if state.running:
            state.pos = min(len(test), state.pos + speed // 2)
            if state.pos >= len(test):
                state.running = False
        seen = test.iloc[:state.pos]
        flagged = seen[seen[key] >= threshold]
        tp = int(flagged["Class"].sum())
        fp = len(flagged) - tp
        missed = int(seen["Class"].sum()) - tp
        status = ("Running" if state.running else
                  "Finished" if state.pos >= len(test) else "Paused" if state.pos else "Ready")
        st.markdown(f"<div class='owner' style='margin-top:0'>Status: <b style='color:{NAVY}'>{status}</b> · "
                    f"Transaction time: <b style='color:{NAVY}'>"
                    f"{clock(seen['Time_raw'].iloc[-1]) if len(seen) else 'Day 1, 00:00'}</b> · "
                    f"{state.pos:,} of {len(test):,} test transactions · alert threshold {threshold:.3f} "
                    f"(chosen on validation)</div>", unsafe_allow_html=True)
        m = st.columns(5)
        m[0].metric("Processed", f"{len(seen):,}")
        m[1].metric("Alerts raised", f"{len(flagged):,}")
        m[2].metric("Frauds caught", f"{tp}")
        m[3].metric("False alarms", f"{fp}")
        m[4].metric("Frauds missed", f"{missed}")
        left, right = st.columns([1.6, 1])
        with left:
            recent = seen.iloc[-3000:]
            fig = go.Figure()
            for label, color, name, size in [(0, TEAL, "Legitimate", 4), (1, RED, "Fraud", 11)]:
                part = recent[recent["Class"] == label]
                fig.add_trace(go.Scattergl(x=part["Time_raw"] / 3600, y=part[key].clip(lower=2e-6), mode="markers",
                                           name=name, marker=dict(color=color, size=size, opacity=0.6)))
            fig.add_hline(y=threshold, line=dict(color=NAVY, dash="dash"), annotation_text="alert threshold")
            fig.update_yaxes(type="log", title="Fraud score (log)", range=[-6, 0.1])
            fig.update_xaxes(title="Hours since start of data")
            fig.update_layout(title="Fraud score of the last 3,000 transactions")
            st.plotly_chart(style(fig, 400), key="mon_chart")
        with right:
            st.markdown("**Alert queue**, newest first")
            outcome = {1: "<span class='tag red'>CONFIRMED FRAUD</span>",
                       0: "<span class='tag amber'>FALSE ALARM</span>"}
            rows_html = "".join(
                f"<tr><td class='num'>{clock(r.Time_raw)}</td><td class='num'>€{r.Amount_raw:,.2f}</td>"
                f"<td class='num'>{getattr(r, key):.3f}</td><td>{outcome[int(r.Class)]}</td></tr>"
                for r in flagged.iloc[::-1].head(10).itertuples())
            if not rows_html:
                rows_html = "<tr><td colspan='4' style='color:#8D99AE'>No alerts yet. Press Start.</td></tr>"
            st.markdown(f"<table class='grid'><tr><th>Time</th><th>Amount</th><th>Score</th><th>Outcome</th></tr>"
                        f"{rows_html}</table>", unsafe_allow_html=True)
            st.caption("Outcome comes from the dataset's label, which a bank would learn later from the "
                       "cardholder or an analyst.")

    monitor()

# ---------------------------------------------------------------- 7 threshold
with tabs[6]:
    owner("Presented by Manya · thresholds are chosen on validation, then applied once to the test set")
    top = st.columns([1.3, 2, 1])
    th_model = top[0].selectbox("Model", list(MODELS), key="th_model")
    key = MODELS[th_model]
    if top[2].button("Use validation threshold", width="stretch"):
        st.session_state["th"] = float(round(THRESHOLDS[key], 3))
    st.session_state.setdefault("th", float(round(THRESHOLDS["lgbm_class_weight"], 3)))
    threshold = top[1].slider("Decision threshold", 0.001, 0.999, step=0.001, format="%.3f", key="th")
    y_true = test["Class"].to_numpy()
    y_score = test[key].to_numpy()
    pred = y_score >= threshold
    tp, fp = int((pred & (y_true == 1)).sum()), int((pred & (y_true == 0)).sum())
    fn, tn = int(y_true.sum()) - tp, int((y_true == 0).sum()) - fp
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    m = st.columns(5)
    m[0].metric("Precision", f"{precision:.1%}")
    m[1].metric("Recall", f"{recall:.1%}")
    m[2].metric("F1", f"{2 * precision * recall / max(precision + recall, 1e-9):.3f}")
    m[3].metric("Alerts per 10,000", f"{(tp + fp) / len(test) * 10_000:.1f}")
    m[4].metric("PR-AUC (any threshold)", f"{average_precision_score(y_true, y_score):.4f}")
    left, right = st.columns(2)
    with left:
        fig = go.Figure(go.Heatmap(z=[[tn, fp], [fn, tp]], x=["Predicted legit", "Predicted fraud"],
                                   y=["Actual legit", "Actual fraud"], colorscale=[[0, "#F4F6F9"], [1, "#9DB4C0"]],
                                   showscale=False, text=[[f"{tn:,}", f"{fp:,}"], [f"{fn}", f"{tp}"]],
                                   texttemplate="%{text}", textfont=dict(size=26)))
        fig.update_yaxes(autorange="reversed")
        fig.update_layout(title=f"Confusion matrix at threshold {threshold:.3f}")
        st.plotly_chart(style(fig), key="cm")
    with right:
        p, r, _ = precision_recall_curve(y_true, y_score)
        fig = go.Figure(go.Scatter(x=r, y=p, line=dict(color=NAVY, width=3), name="PR curve"))
        fig.add_trace(go.Scatter(x=[recall], y=[precision], mode="markers", marker=dict(color=RED, size=16),
                                 name="current threshold"))
        fig.update_layout(title="Precision-recall trade-off (test set)", showlegend=False)
        fig.update_xaxes(title="Recall", range=[0, 1.02])
        fig.update_yaxes(title="Precision", range=[0, 1.05])
        st.plotly_chart(style(fig), key="pr")

# ---------------------------------------------------------------- 8 explainability
with tabs[7]:
    owner("Presented by Rajguru · module: explainability (src/explainability.py) · SHAP TreeExplainer, computed live")
    caught = test[(test["Class"] == 1) & (test["lgbm_class_weight"] >= THRESHOLDS["lgbm_class_weight"])]
    options = {f"Caught fraud · row_id {int(r.row_id)} · €{r.Amount_raw:,.2f}": int(r.row_id) for r in caught.itertuples()}
    missed_rows = test[(test["Class"] == 1) & (test["lgbm_class_weight"] < THRESHOLDS["lgbm_class_weight"])]
    options |= {f"Missed fraud · row_id {int(r.row_id)} · €{r.Amount_raw:,.2f}": int(r.row_id)
                for r in missed_rows.itertuples()}
    false_alarms = test[(test["Class"] == 0) & (test["lgbm_class_weight"] >= THRESHOLDS["lgbm_class_weight"])]
    options |= {f"False alarm · row_id {int(r.row_id)} · €{r.Amount_raw:,.2f}": int(r.row_id)
                for r in false_alarms.itertuples()}
    label = st.selectbox("Transaction to explain", list(options), key="explain_pick")
    row = test[test["row_id"] == options[label]]
    x = row[FEATURES].astype(float)
    values, base = shap_row(x)
    order = np.argsort(-np.abs(values))
    top_idx, rest = order[:9], order[9:]
    raw = base + values.sum()
    probability = 1 / (1 + np.exp(-raw))
    left, right = st.columns([1.5, 1])
    with left:
        names = [f"{FEATURES[i]} = {x.iloc[0, i]:.2f}" for i in top_idx] + [f"{len(rest)} other features"]
        contrib = [float(values[i]) for i in top_idx] + [float(values[rest].sum())]
        fig = go.Figure(go.Waterfall(orientation="h", y=["Average transaction", *names, "This transaction"],
                                     x=[base, *contrib, 0], measure=["absolute", *["relative"] * len(contrib), "total"],
                                     increasing=dict(marker_color=RED), decreasing=dict(marker_color=TEAL),
                                     totals=dict(marker_color=NAVY), connector=dict(line=dict(color=GREY))))
        fig.update_yaxes(autorange="reversed")
        fig.update_layout(title=f"Why the model scored this transaction {probability:.1%} fraud (log-odds)")
        st.plotly_chart(style(fig, 470), key="waterfall")
    with right:
        st.metric("Model's fraud probability", f"{probability:.1%}")
        st.markdown(f"<span style='color:{RED}; font-weight:700'>Red</span> pushes toward fraud · "
                    f"<span style='color:{TEAL}; font-weight:700'>green</span> pushes toward legitimate",
                    unsafe_allow_html=True)
        st.caption("V1-V28 are anonymized principal components (PCA), so they tell us *which* signals matter "
                   "but not their business meaning.")
        bil = json.loads((DATA / "bilstm_shap_summary.json").read_text())
        steps = bil["by_step"]
        fig = go.Figure(go.Bar(x=[f"t-{len(steps) - 1 - i}" if i < len(steps) - 1 else "now" for i in range(len(steps))],
                               y=steps, marker_color=[RED if i == len(steps) - 1 else GREY for i in range(len(steps))]))
        fig.update_layout(title="BiLSTM: SHAP weight per time step")
        st.plotly_chart(style(fig, 250), key="bilstm_steps")
        st.caption(f"The BiLSTM puts {bil['share_current_transaction']:.0%} of its weight on the current transaction "
                   "and spreads the rest thinly over the past: no customer history to learn from.")

# ---------------------------------------------------------------- 9 verification
with tabs[8]:
    owner("Presented by Kanishq · modules: checks and one-command run (src/checks.py, src/run_all.py)")
    left, right = st.columns([1.3, 1])
    with left:
        st.subheader("Can the reported results be trusted?")
        st.markdown("Eight people built this pipeline and passed files to each other. Before any metric is "
                    "reported, these checks recompute the key facts from the shared files: the split is the "
                    "agreed one, no test transaction leaked into training, every model scored the full test "
                    "set, and the numbers in the report reproduce exactly.")
        if st.button("Run integrity checks", type="primary"):
            started = time.perf_counter()
            sections = []
            split_names = {"train": "Training set", "val": "Validation set", "test": "Test set"}
            rows_ = []
            for name, (rows, frauds) in EXPECTED.items():
                part = stream[stream["split"] == name]
                found = (len(part), int(part["Class"].sum()))
                rows_.append((f"{split_names[name]}: transactions / frauds", f"{rows:,} / {frauds}",
                              f"{found[0]:,} / {found[1]}", found == (rows, frauds)))
            overlap = len(stream) - stream["row_id"].nunique()
            rows_.append(("Transactions in more than one set (leakage)", "0", f"{overlap}", overlap == 0))
            sections.append(("1. Shared data split", rows_))
            rows_ = []
            for label_, key in MODELS.items():
                scores = test[key]
                ok = bool(scores.notna().all() and scores.between(0, 1).all() and len(scores) == 56_962)
                rows_.append((f"{label_}: test transactions scored", "56,962, all between 0 and 1",
                              f"{int(scores.notna().sum()):,}, range {scores.min():.4f} to {scores.max():.4f}", ok))
            sections.append(("2. Model outputs", rows_))
            rows_ = []
            names = {"class_weight": "class weighting", "smote": "SMOTE", "none": "no resampling",
                     "undersample": "undersampling"}
            for row_ in comparison.itertuples():
                pred = test[row_.key] >= row_.threshold
                tp = int((pred & (test["Class"] == 1)).sum())
                fp = int((pred & (test["Class"] == 0)).sum())
                rows_.append((f"{'LightGBM' if row_.model == 'lightgbm' else 'BiLSTM'}, {names[row_.strategy]}: "
                              f"frauds caught / false alarms", f"{row_.tp} / {row_.fp} (report)",
                              f"{tp} / {fp}", (tp, fp) == (row_.tp, row_.fp)))
            sections.append(("3. Reported results reproduce", rows_))
            st.session_state["checks"] = (sections, time.perf_counter() - started)
        st.caption("The full checks are in src/checks.py (file formats, overlaps, counts); src/run_all.py runs "
                   "the whole pipeline with one command.")
    with right:
        st.subheader("Digital wallet extension (PaySim)")
        pay = pd.read_csv(DATA / "paysim_results.csv").iloc[0]
        c = st.columns(2)
        c[0].metric("Test PR-AUC", f"{pay['pr_auc']:.3f}")
        c[1].metric("Precision", f"{pay['precision']:.1%}")
        c = st.columns(2)
        c[0].metric("Frauds caught", f"{int(pay['tp'])} / {int(pay['tp'] + pay['fn'])}")
        c[1].metric("False alarms", f"{int(pay['fp'])}", help=f"Out of {int(pay['fp'] + pay['tn']):,} legitimate "
                                                                  f"test transactions")
        st.caption("LightGBM with class weighting on a 1,000,000-transaction stratified sample of PaySim "
                   "mobile-money data. Strongest signals: origin account balance and transaction type.")
    if "checks" in st.session_state:
        sections, _ = st.session_state["checks"]
        total = sum(len(r) for _, r in sections)
        passed = sum(ok for _, r in sections for *_, ok in r)
        badge = {True: "<span class='tag teal'>VERIFIED</span>", False: "<span class='tag red'>MISMATCH</span>"}
        body = ""
        for title, rows_ in sections:
            body += f"<tr class='section'><td colspan='4'>{title}</td></tr>"
            body += "".join(f"<tr><td>{check}</td><td class='num'>{exp}</td><td class='num'>{found}</td>"
                            f"<td>{badge[bool(ok)]}</td></tr>" for check, exp, found, ok in rows_)
        colour = TEAL if passed == total else RED
        st.markdown(f"<p style='color:{colour}; font-weight:700; margin:14px 0 6px'>{passed} of {total} checks "
                    f"verified</p>"
                    f"<table class='grid'><tr><th>Check</th><th>Expected</th><th>Found</th><th>Status</th></tr>"
                    f"{body}</table>", unsafe_allow_html=True)
