from pathlib import Path
import sys

# Community Cloud launches from the repository root; this also supports local runs.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from threadpoolctl import threadpool_limits

from app.services.prediction import PredictionService
from src import data as D
from src.calibration import calibrate
from src.explainability import build_explainer
from src.preprocessing import build_pipeline, transform_features
from src.threshold_optimizer import CostConfig, cost_summary, optimize_thresholds
from matplotlib import pyplot as plt

st.set_page_config(page_title="Fraud Detection | Risk Desk", page_icon="🛡️", layout="wide")

st.markdown("""
<style>
    .stApp {background: #FFF8ED;}
    .block-container {max-width: 1240px; padding-top: 2.1rem;}
    .hero {background: #632B2D; color: #FFF8ED; padding: 1.65rem 1.9rem;
        border-left: 8px solid #FDCF69; border-radius: 18px; margin-bottom: 1.25rem;}
    .eyebrow {color: #FDCF69; font-size: .77rem; font-weight: 700; letter-spacing: .15em;}
    .hero h1 {color: #FFF8ED; margin: .2rem 0 .4rem; font-size: clamp(1.8rem,5vw,2.65rem);}
    .hero p {color: #F8E5D6; font-size: 1rem; margin: 0; max-width: 780px; line-height: 1.5;}
    [data-testid="stMetric"] {background: #FFFCF6; border: 1px solid #E9D8C5;
        border-top: 3px solid #F79C53; padding: .8rem 1rem; border-radius: 12px;}
    [data-testid="stMetricValue"] {font-size: 1.7rem; color: #632B2D;}
    .risk-card {border: 1px solid #E9D8C5; border-radius: 14px; padding: 1.15rem;
        background: #FFFCF6; margin-bottom:.8rem;}
    .small-label {text-transform: uppercase; font-size: .75rem; letter-spacing: .08em;
        font-weight: 700; color: #632B2D;}
    .risk-value {font-size: 2.1rem; font-weight: 700; line-height: 1.3; color: #632B2D;}
    .risk-track {height: 15px; display: flex; position: relative; border: 1px solid #E9D8C5;
        border-radius: 8px; margin: 1rem 0 .45rem;}
    .risk-needle {position:absolute; top:-5px; width:3px; height:25px; background:#632B2D;}
    .risk-note {font-size:.83rem; color:#634F48; margin: .3rem 0;}
    .feature-table {width:100%; font-size:.84rem; background:#FFFCF6;}
    .feature-table th {background:#F6E8D8; color:#632B2D;}
    @media(max-width:650px) {.hero {padding:1rem;} .block-container {padding-top:1.3rem;}}
</style>
<div class="hero">
    <div class="eyebrow">FRAUD DETECTION / INTERACTIVE MODEL LAB</div>
    <h1>Transaction risk desk</h1>
    <p>Test probability calibration, cost-sensitive decisions and SHAP explanations
       with a real machine-learning pipeline trained on fictional transactions.</p>
</div>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Preparing the lightweight synthetic model...")
def demo_model():
    # No real files, transaction records or pre-existing model artifacts are loaded.
    cleaned, _ = D.clean(D.generate_synthetic(6000, fraud_rate=0.04, seed=D.SEED))
    train, val, test = D.split(cleaned)
    D.check_leakage(train, val, test)
    Xtr, ytr = D.split_xy(train)
    Xva, yva = D.split_xy(val)
    Xte, yte = D.split_xy(test)
    estimator = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=D.SEED)
    with threadpool_limits(limits=1):
        base = build_pipeline(estimator).fit(Xtr, ytr)
        model = calibrate(base, Xtr, ytr, method="sigmoid", cv=3)
        pv = model.predict_proba(Xva)[:, 1]
        pt = model.predict_proba(Xte)[:, 1]
    cfg = CostConfig()
    thresholds = optimize_thresholds(yva, pv, cfg)
    metadata = {
        "model_version": "demo-synthetic-v1",
        "model_name": "logistic_regression",
        "calibration_method": "sigmoid",
        "is_synthetic": True,
        "review_threshold": thresholds.review_threshold,
        "block_threshold": thresholds.block_threshold,
    }
    explainer = build_explainer(base, transform_features(base, Xtr.iloc[:100]))
    service = PredictionService(model, base, metadata, explainer, top_k=6)
    # Select demonstrative held-out fictional rows, never real transactions.
    presets = {}
    for label, mask, target in [
        ("Low-risk sample", pt < thresholds.review_threshold, 0.0),
        ("Review-zone sample", (pt >= thresholds.review_threshold) & (pt < thresholds.block_threshold),
         (thresholds.review_threshold + thresholds.block_threshold) / 2),
        ("High-risk sample", pt >= thresholds.block_threshold, 1.0),
    ]:
        indices = np.flatnonzero(mask)
        if indices.size:
            i = int(indices[np.argmin(np.abs(pt[indices] - target))])
            presets[label] = Xte.iloc[i].fillna(0).astype(float).to_dict()
    if not presets:
        presets["Synthetic sample"] = Xte.iloc[0].fillna(0).astype(float).to_dict()
    return service, presets, yva, pv, yte, pt

service, presets, yva, pv, yte, pt = demo_model()
st.info("Public sandbox: only generated test data. No card details, external calls, or real payment decisions. Synthetic results are not real-world performance.")

tab_score, tab_policy, tab_report = st.tabs(["01 · Score a transaction", "02 · Policy lab", "03 · Saved evaluation"])

with tab_score:
    input_col, output_col = st.columns([1, 1.15], gap="large")
    with input_col:
        st.subheader("Transaction inputs")
        st.caption("Select a fictional example, then edit features to see how the model responds.")
        preset = st.selectbox("Synthetic example", list(presets), key="preset")
        values = presets[preset].copy()
        with st.form("transaction_form"):
            values["Amount"] = st.number_input("Amount (example units)", min_value=0.0,
                max_value=100000.0, value=float(min(values["Amount"], 100000)), step=10.0, key=f"{preset}_amount")
            values["Time"] = st.number_input("Time (seconds since first transaction)", min_value=0.0,
                max_value=172800.0, value=float(values["Time"]), step=3600.0, key=f"{preset}_time")
            st.caption("Anonymized PCA components (not named financial or personal features)")
            main_features = ["V3", "V4", "V10", "V11", "V12", "V14"]
            pairs = st.columns(2)
            for i, feature in enumerate(main_features):
                values[feature] = pairs[i % 2].number_input(feature, value=float(values[feature]),
                    min_value=-20.0, max_value=20.0, step=0.25, key=f"{preset}_{feature}")
            with st.expander("Edit remaining anonymized features"):
                pairs = st.columns(2)
                for i, feature in enumerate(f for f in D.PCA_FEATURES if f not in main_features):
                    values[feature] = pairs[i % 2].number_input(feature, value=float(values[feature]),
                        min_value=-20.0, max_value=20.0, step=0.25, key=f"{preset}_{feature}")
            st.form_submit_button("Score transaction", type="primary", use_container_width=True)
        st.caption("Pipeline: feature engineering → imputation → scaling → classifier → calibration → decision policy.")
    with output_col:
        st.subheader("Model decision")
        result = service.predict(values, explain=True)
        probability = result["fraud_probability"]
        review = result["decision_policy"]["review_threshold"]
        block = result["decision_policy"]["block_threshold"]
        decision = result["decision"]
        decision_color = {"APPROVE": "#0F766E", "REVIEW": "#A45A10", "BLOCK": "#C13812"}[decision]
        decision_note = {
            "APPROVE": "Below the configured review threshold.",
            "REVIEW": "Risk falls inside the manual review interval.",
            "BLOCK": "Risk meets the configured block threshold.",
        }[decision]
        st.markdown(f"""
        <div class="risk-card">
        <div class="small-label">Calibrated probability</div>
        <div class="risk-value">{probability:.2%} <span style="font-size:1.15rem;color:{decision_color}">{decision}</span></div>
        <div class="risk-track" aria-label="Risk thresholds and model score">
            <div style="width:{review*100:.4f}%;background:#81B6A2;border-radius:7px 0 0 7px"></div>
            <div style="width:{(block-review)*100:.4f}%;background:#FDCF69"></div>
            <div style="width:{(1-block)*100:.4f}%;background:#D47E5D;border-radius:0 7px 7px 0"></div>
            <div class="risk-needle" style="left:{min(99.8,max(0,probability*100)):.4f}%"></div>
        </div>
        <div class="risk-note">Approve &lt; {review:.4f} · Review ≥ {review:.4f} · Block ≥ {block:.4f}</div>
        <div class="risk-note">{decision_note} The demo policy was optimized on synthetic validation data.</div>
        </div>""", unsafe_allow_html=True)
        explanation = result["explanation"]
        st.subheader("Why this score?")
        if explanation:
            factors = pd.DataFrame(explanation["top_factors"])
            fig, ax = plt.subplots(figsize=(7, 3), facecolor="#FFF8ED")
            ax.set_facecolor("#FFF8ED")
            ordered = factors.iloc[::-1]
            ax.barh(ordered["feature"], ordered["shap_value"],
                    color=["#C13812" if v > 0 else "#0F766E" for v in ordered["shap_value"]])
            ax.axvline(0, color="#632B2D", linewidth=0.8)
            ax.set_xlabel("SHAP contribution (log-odds)")
            ax.spines[["top", "right", "left"]].set_visible(False)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
            st.markdown(factors[["feature", "value", "effect", "shap_value"]].to_html(
                index=False, classes="feature-table"), unsafe_allow_html=True)
            st.caption("SHAP explains the uncalibrated logistic model in log-odds, not the calibrated probability. Positive values increase model risk; negative values reduce it.")
        else:
            st.warning("Explanation unavailable.")

with tab_policy:
    st.subheader("Explore the cost-sensitive policy")
    st.caption("Change the illustrative costs. Thresholds are optimized on fictional validation labels, then measured on the fictional held-out set.")
    left, right = st.columns([1, 1.2], gap="large")
    with left:
        cfg = CostConfig(
            missed_fraud_cost=st.slider("Missed fraud cost", 50, 1000, 500, step=50),
            false_block_cost=st.slider("False block cost", 5, 150, 30, step=5),
            review_cost=st.slider("Manual review cost", 1, 25, 5),
            review_catch_rate=st.slider("Review catch rate (%)", 50, 100, 95) / 100,
        )
    with right:
        three_way = optimize_thresholds(yva, pv, cfg, allow_review=True)
        binary = optimize_thresholds(yva, pv, cfg, allow_review=False)
        a = cost_summary(yte, pt, three_way.review_threshold, three_way.block_threshold, cfg)
        b = cost_summary(yte, pt, binary.review_threshold, binary.block_threshold, cfg)
        default = cost_summary(yte, pt, 0.5, 0.5, cfg)
        cards = st.columns(2)
        cards[0].metric("Review threshold", f"{three_way.review_threshold:.2%}")
        cards[1].metric("Block threshold", f"{three_way.block_threshold:.2%}")
        costs = pd.DataFrame(
            {"Policy": ["Default 0.5", "Optimized binary", "Three-way policy"],
             "Modeled cost": [default["total_cost"], b["total_cost"], a["total_cost"]]}
        ).set_index("Policy")
        fig, ax = plt.subplots(figsize=(7, 3), facecolor="#FFF8ED")
        ax.set_facecolor("#FFF8ED")
        ax.bar(costs.index, costs["Modeled cost"], color=["#BE9DB8", "#F79C53", "#0F766E"])
        ax.set_ylabel("Illustrative cost")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        count1, count2, count3 = st.columns(3)
        count1.metric("Approve", a["n_approve"])
        count2.metric("Review", a["n_review"])
        count3.metric("Block", a["n_block"])
        st.caption("These sliders affect this policy comparison only. No actual financial savings or production transactions are represented.")
    st.markdown("**Live synthetic model metrics**")
    m1, m2, m3 = st.columns(3)
    m1.metric("PR-AUC (synthetic)", f"{average_precision_score(yte, pt):.3f}")
    m2.metric("ROC-AUC (synthetic)", f"{roc_auc_score(yte, pt):.3f}")
    m3.metric("Brier score (synthetic)", f"{brier_score_loss(yte, pt):.4f}")

with tab_report:
    st.subheader("Original offline evaluation")
    st.markdown("The aggregate report from the project's saved ULB/Worldline run is shown separately. The deployed sandbox **does not** use that dataset or trained model.")
    m1, m2, m3 = st.columns(3)
    m1.metric("Cleaned transactions", "283,726")
    m2.metric("Test PR-AUC", "0.8101")
    m3.metric("Recall at 1% FPR", "85.26%")
    st.caption("Saved held-out results: isotonic-calibrated random forest; not independently retrained for this demo.")
    c1, c2 = st.columns(2)
    c1.image(str(ROOT / "reports" / "pr_curves_test.png"), caption="Saved test precision-recall curves", use_container_width=True)
    c2.image(str(ROOT / "reports" / "cost_vs_threshold.png"), caption="Saved modeled validation cost", use_container_width=True)
    st.markdown(
        "[Read the original evaluation report](https://github.com/Ayush-Pathakk/fraud-detection/blob/main/reports/evaluation_report.md) · "
        "[View source and tests](https://github.com/Ayush-Pathakk/fraud-detection)"
    )
    st.caption("Offline evaluation limitations: anonymized inputs, one held-out split and modeled decision costs; no production validation.")
