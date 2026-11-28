"""Streamlit UI for the Agentic Spam Email Detection System."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.agent import DEFAULT_NIM_MODEL, SpamExplanationAgent
from src.constants import CAPITAL_RUN_COLS, FEATURE_COLUMNS, TARGET_COLUMN
from src.predict import load_model_bundle
from src.preprocessing import DEFAULT_DATA_CSV, load_clean_dataset
from src.train import BEST_MODEL_PATH, EVAL_RESULTS_PATH, train_and_evaluate

SAMPLE_SPAM = """Subject: URGENT!! CLAIM YOUR FREE $5,000 CASH PRIZE NOW!!!

CONGRATULATIONS! You have been selected to receive a FREE $5,000 credit reward!
Make money fast with our exclusive internet business order — 000s of people
already received their FREE cash!

Click here immediately to order your package or reply with your credit card details.
To remove your email address from future mailings, reply REMOVE now!!
"""

SAMPLE_HAM = """Subject: Re: Project meeting schedule for HP Labs 1999 conference

Hi George,

Thanks for sending the project report and data tables from the CS lab meeting.
I will review the original technology draft tomorrow pm and send my notes directly
before the conference call at 650-857-4150.

Best regards,
Alex
"""


st.set_page_config(
    page_title="Agentic Spam Email Detection",
    page_icon="🛡️",
    layout="wide",
)


@st.cache_resource
def ensure_models_ready() -> None:
    """Ensure trained model artifacts exist and load cleanly; train if missing or incompatible."""
    needs_training = not (BEST_MODEL_PATH.exists() and EVAL_RESULTS_PATH.exists())
    if not needs_training:
        try:
            load_model_bundle(str(BEST_MODEL_PATH))
        except Exception:
            load_model_bundle.cache_clear()
            needs_training = True

    if needs_training:
        with st.spinner("Trained model not found or incompatible. Training ML models (first launch)..."):
            train_and_evaluate(save_figures=False)
        load_model_bundle.cache_clear()
        load_eval_results.clear()


@st.cache_data
def load_eval_results() -> dict:
    if not EVAL_RESULTS_PATH.exists():
        return {}
    with open(EVAL_RESULTS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_eda_data() -> tuple[pd.DataFrame, dict]:
    return load_clean_dataset(DEFAULT_DATA_CSV)


def build_probability_gauge(spam_prob: float) -> go.Figure:
    pct = spam_prob * 100.0
    bar_color = "#D64550" if spam_prob >= 0.5 else "#2E86AB"
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pct,
            number={"suffix": "%", "font": {"size": 36}},
            title={"text": "Spam Probability", "font": {"size": 18}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": bar_color},
                "steps": [
                    {"range": [0, 35], "color": "#E8F4F8"},
                    {"range": [35, 65], "color": "#FFF6E0"},
                    {"range": [65, 100], "color": "#FDECEC"},
                ],
                "threshold": {
                    "line": {"color": "#111111", "width": 3},
                    "thickness": 0.8,
                    "value": 50,
                },
            },
        )
    )
    fig.update_layout(height=270, margin=dict(l=20, r=20, t=50, b=10))
    return fig


def render_sidebar(eval_results: dict) -> tuple[str, str]:
    st.sidebar.title("🛡️ Spam Detection System")
    st.sidebar.caption(
        "Classical ML (UCI Spambase, Hopkins et al., HP Labs 1999) + "
        "Agentic Explanation via NVIDIA NIM"
    )

    if eval_results:
        best_name = eval_results.get("best_model", "N/A")
        best_metrics = next(
            (m for m in eval_results.get("models", []) if m["model"] == best_name),
            None,
        )
        st.sidebar.subheader("Active ML Model")
        st.sidebar.success(f"**{best_name}**")
        if best_metrics:
            c1, c2 = st.sidebar.columns(2)
            c1.metric("Spam Precision", f"{best_metrics['precision']:.2%}")
            c2.metric("F1 Score", f"{best_metrics['f1']:.2%}")
            c3, c4 = st.sidebar.columns(2)
            c3.metric("ROC-AUC", f"{best_metrics['roc_auc']:.4f}")
            c4.metric("Accuracy", f"{best_metrics['accuracy']:.2%}")

    st.sidebar.divider()
    st.sidebar.subheader("NVIDIA NIM Agent Config")
    env_key = os.getenv("NVIDIA_API_KEY", "")
    if not env_key or env_key == "nvapi-your-key-here":
        try:
            env_key = str(st.secrets.get("NVIDIA_API_KEY", ""))
        except Exception:
            env_key = ""
    api_key = st.sidebar.text_input(
        "NVIDIA API Key",
        value="" if env_key == "nvapi-your-key-here" else env_key,
        type="password",
        help="Optional. Enter your nvapi-... key for live Llama 3.1 NIM tool-calling.",
    )
    nim_model = st.sidebar.selectbox(
        "NIM Model",
        options=[
            DEFAULT_NIM_MODEL,
            "meta/llama-3.1-70b-instruct",
            "nvidia/llama-3.1-nemotron-70b-instruct",
        ],
        index=0,
    )
    if api_key.strip():
        st.sidebar.info(f"NIM Live Mode (`{nim_model}`)")
    else:
        st.sidebar.info("Rule-Based Second Opinion Active (add an API key above for live NIM LLM)")

    return api_key.strip(), nim_model


def render_tab_analyzer(api_key: str, nim_model: str) -> None:
    st.header("Email Analyzer & Agentic Explanation")
    st.write(
        "Paste any raw email below. The feature extractor converts the text into the "
        "57 canonical UCI Spambase features, runs the trained classifier, and invokes "
        "the NVIDIA NIM agent for structured explanation and second-opinion verification."
    )

    if "email_input_text" not in st.session_state:
        st.session_state.email_input_text = SAMPLE_SPAM
    if "analysis_state" not in st.session_state:
        st.session_state.analysis_state = None
    if "followup_history" not in st.session_state:
        st.session_state.followup_history = []

    b1, b2, b3, _ = st.columns([1.2, 1.2, 1.0, 4.0])
    if b1.button("Load Sample Spam", use_container_width=True):
        st.session_state.email_input_text = SAMPLE_SPAM
        st.session_state.analysis_state = None
        st.session_state.followup_history = []
    if b2.button("Load Sample Ham", use_container_width=True):
        st.session_state.email_input_text = SAMPLE_HAM
        st.session_state.analysis_state = None
        st.session_state.followup_history = []
    if b3.button("Clear", use_container_width=True):
        st.session_state.email_input_text = ""
        st.session_state.analysis_state = None
        st.session_state.followup_history = []

    email_text = st.text_area(
        "Raw Email Content",
        key="email_input_text",
        height=200,
        placeholder="Paste email subject and body here...",
    )

    if st.button("Analyze Email", type="primary"):
        if not email_text.strip():
            st.error("Please enter or paste an email before running analysis.")
            return
        if not BEST_MODEL_PATH.exists():
            st.error("Trained model not found. Run `python -m src.train` first.")
            return

        with st.spinner("Extracting 57 features, running ML model, and querying agent..."):
            agent = SpamExplanationAgent(api_key=api_key, model=nim_model)
            prediction, analysis = agent.analyze_email(email_text)
            st.session_state.analysis_state = {
                "email_text": email_text,
                "prediction": prediction,
                "analysis": analysis,
            }
            st.session_state.followup_history = []

    state = st.session_state.analysis_state
    if not state:
        return

    pred = state["prediction"]
    analysis = state["analysis"]

    st.divider()
    left_col, right_col = st.columns([1.1, 1.6])

    with left_col:
        st.plotly_chart(build_probability_gauge(pred.spam_probability), use_container_width=True)
        if pred.is_spam:
            st.error(f"### ML Verdict: SPAM ({pred.spam_probability:.1%})")
        else:
            st.success(f"### ML Verdict: HAM ({pred.ham_probability:.1%} legitimate)")
        st.caption(f"Classifier: `{pred.model_name}`")

    with right_col:
        st.subheader("Agent Plain-English Verdict")
        st.info(analysis.plain_english_verdict)

        m1, m2, m3 = st.columns(3)
        m1.metric("ML Label", analysis.ml_label.upper(), f"{analysis.ml_spam_probability:.1%} spam")
        m2.metric(
            "LLM Second Opinion",
            analysis.llm_second_opinion_label.upper(),
            f"{analysis.llm_second_opinion_confidence:.0%} conf.",
        )
        m3.metric(
            "ML vs LLM Agreement",
            "Agree" if analysis.agrees_with_ml else "Disagree",
            "Rule-Based" if analysis.used_fallback else "Live NIM",
        )

        st.markdown(f"**LLM Second-Opinion Reasoning:** {analysis.llm_second_opinion_reasoning}")
        if analysis.key_signals:
            st.markdown("**Key Signals Identified:**")
            for sig in analysis.key_signals:
                st.markdown(f"- {sig}")

    # Top contributing features chart
    st.subheader("Top Contributing Spambase Features (Local Signal Impact)")
    contrib_df = pd.DataFrame(
        [
            {
                "Feature": c.display_name,
                "Value": c.value,
                "Contribution": c.contribution,
                "Direction": "Pushes Spam" if c.direction == "spam" else "Pushes Ham",
            }
            for c in pred.top_contributing_features
        ]
    ).sort_values("Contribution", ascending=True)

    fig_contrib = px.bar(
        contrib_df,
        x="Contribution",
        y="Feature",
        color="Direction",
        orientation="h",
        hover_data=["Value"],
        color_discrete_map={"Pushes Spam": "#D64550", "Pushes Ham": "#2E86AB"},
    )
    fig_contrib.update_layout(height=340, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig_contrib, use_container_width=True)

    with st.expander("Inspect Extracted 57-Feature Spambase Vector"):
        feat_df = pd.DataFrame(
            [{"feature": k, "value": v} for k, v in pred.features.items()]
        )
        st.dataframe(feat_df, use_container_width=True, height=280)

    # Follow-up Q&A section
    st.subheader("Ask Follow-Up Questions About This Email")
    for turn in st.session_state.followup_history:
        with st.chat_message(turn["role"]):
            st.write(turn["content"])

    followup_q = st.text_input(
        "Follow-up question",
        placeholder="e.g., Why did '$' and 'free' increase the spam score?",
        key="followup_question_input",
    )
    if st.button("Ask Agent"):
        if followup_q.strip():
            agent = SpamExplanationAgent(api_key=api_key, model=nim_model)
            with st.spinner("Generating grounded answer..."):
                resp = agent.answer_followup(
                    email_text=state["email_text"],
                    question=followup_q.strip(),
                    prediction=pred,
                    analysis=analysis,
                    chat_history=st.session_state.followup_history,
                )
            st.session_state.followup_history.append({"role": "user", "content": followup_q.strip()})
            st.session_state.followup_history.append({"role": "assistant", "content": resp.answer})
            st.rerun()


def render_tab_models(eval_results: dict) -> None:
    st.header("Model Comparison & Evaluation Dashboard")
    if not eval_results:
        st.warning("No evaluation results found. Run `python -m src.train` first.")
        return

    models = eval_results["models"]
    stats = eval_results["dataset_stats"]

    k1, k2, k3, k4 = st.columns(4)
    best = models[0]
    k1.metric("Best Overall Model", best["model"])
    k2.metric("Best F1 Score", f"{best['f1']:.4f}")
    k3.metric("Spam Precision (Priority)", f"{best['precision']:.4f}")
    k4.metric("Train / Test Split", f"{stats['train_rows']} / {stats['test_rows']}")

    st.info(
        "**Evaluation Focus:** Spam Precision is prioritized because false positives "
        "(routing legitimate mail to spam) carry higher user cost than an occasional missed spam email."
    )

    table_df = pd.DataFrame(
        [
            {
                "Model": m["model"],
                "Accuracy": m["accuracy"],
                "Spam Precision": m["precision"],
                "Recall": m["recall"],
                "F1 Score": m["f1"],
                "ROC-AUC": m["roc_auc"],
                "5-Fold CV F1": m["cv_f1_mean"],
                "Best Hyperparameters": json.dumps(m["best_params"]),
            }
            for m in models
        ]
    )
    st.dataframe(table_df, use_container_width=True, hide_index=True)

    c1, c2 = st.columns([1.3, 1.0])
    with c1:
        st.subheader("ROC Curves (Stratified 20% Test Set)")
        fig_roc = go.Figure()
        for m in models:
            fig_roc.add_trace(
                go.Scatter(
                    x=m["roc_fpr"],
                    y=m["roc_tpr"],
                    mode="lines",
                    name=f"{m['model']} (AUC={m['roc_auc']:.4f})",
                )
            )
        fig_roc.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                line=dict(dash="dash", color="gray"),
                name="Random Baseline",
            )
        )
        fig_roc.update_layout(
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            height=420,
            margin=dict(l=20, r=20, t=20, b=20),
        )
        st.plotly_chart(fig_roc, use_container_width=True)

    with c2:
        st.subheader("Confusion Matrix Viewer")
        selected_name = st.selectbox("Select Model", [m["model"] for m in models])
        selected = next(m for m in models if m["model"] == selected_name)
        cm = np.array(selected["confusion_matrix"])
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            x=["Pred Ham (0)", "Pred Spam (1)"],
            y=["Actual Ham (0)", "Actual Spam (1)"],
            color_continuous_scale="Blues",
        )
        fig_cm.update_layout(height=360, margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig_cm, use_container_width=True)
        fp = int(cm[0][1])
        fn = int(cm[1][0])
        st.caption(f"False Positives (Ham flagged as Spam): **{fp}** | False Negatives: **{fn}**")

    st.subheader("Global Feature Interpretability")
    f1_col, f2_col = st.columns(2)
    with f1_col:
        rf_imp = eval_results.get("rf_feature_importances", {})
        rf_df = pd.DataFrame(list(rf_imp.items())[:15], columns=["Feature", "Importance"]).iloc[::-1]
        fig_rf = px.bar(
            rf_df,
            x="Importance",
            y="Feature",
            orientation="h",
            title="Top 15 Random Forest Feature Importances",
            color_discrete_sequence=["#2E86AB"],
        )
        fig_rf.update_layout(height=420)
        st.plotly_chart(fig_rf, use_container_width=True)

    with f2_col:
        lr_coef = eval_results.get("lr_coefficients", {})
        lr_df = pd.DataFrame(list(lr_coef.items())[:15], columns=["Feature", "Coefficient"]).iloc[::-1]
        lr_df["Direction"] = lr_df["Coefficient"].apply(lambda v: "Spam (+)" if v >= 0 else "Ham (-)")
        fig_lr = px.bar(
            lr_df,
            x="Coefficient",
            y="Feature",
            color="Direction",
            orientation="h",
            title="Top 15 Logistic Regression Standardized Coefficients",
            color_discrete_map={"Spam (+)": "#D64550", "Ham (-)": "#2E86AB"},
        )
        fig_lr.update_layout(height=420)
        st.plotly_chart(fig_lr, use_container_width=True)


def render_tab_eda() -> None:
    st.header("UCI Spambase Dataset Explorer (EDA)")
    df_clean, stats = load_eda_data()

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Raw Rows", f"{stats['raw_rows']:,}")
    m2.metric("Duplicates Dropped", f"{stats['duplicate_rows_dropped']:,}")
    m3.metric("Clean Rows", f"{stats['clean_rows']:,}")
    m4.metric("Null Values", f"{stats['null_values']}")

    c1, c2 = st.columns([1.0, 1.4])
    with c1:
        counts = df_clean[TARGET_COLUMN].value_counts().sort_index()
        dist_df = pd.DataFrame(
            {
                "Class": ["Ham (0)", "Spam (1)"],
                "Count": [int(counts[0]), int(counts[1])],
            }
        )
        fig_dist = px.bar(
            dist_df,
            x="Class",
            y="Count",
            color="Class",
            text="Count",
            title="Deduplicated Class Distribution",
            color_discrete_map={"Ham (0)": "#2E86AB", "Spam (1)": "#D64550"},
        )
        fig_dist.update_layout(height=360, showlegend=False)
        st.plotly_chart(fig_dist, use_container_width=True)

    with c2:
        default_feats = ["char_freq_$", "char_freq_!", "word_freq_free", "word_freq_remove"]
        chosen_feats = st.multiselect(
            "Compare Mean Feature Values (Spam vs Ham)",
            options=list(FEATURE_COLUMNS),
            default=default_feats,
        )
        if chosen_feats:
            means = df_clean.groupby(TARGET_COLUMN)[chosen_feats].mean().T.reset_index()
            means.columns = ["Feature", "Ham (0)", "Spam (1)"]
            melted = means.melt(id_vars="Feature", var_name="Class", value_name="Mean Value")
            fig_sep = px.bar(
                melted,
                x="Feature",
                y="Mean Value",
                color="Class",
                barmode="group",
                title="Top Separating Features: Spam vs Ham Means",
                color_discrete_map={"Ham (0)": "#2E86AB", "Spam (1)": "#D64550"},
            )
            fig_sep.update_layout(height=360)
            st.plotly_chart(fig_sep, use_container_width=True)

    st.subheader("Capital Run-Length Features (log1p Scale)")
    cap_cols = st.columns(3)
    for col_widget, cap_feat in zip(cap_cols, CAPITAL_RUN_COLS):
        box_df = pd.DataFrame(
            {
                "Class": df_clean[TARGET_COLUMN].map({0: "Ham", 1: "Spam"}),
                "log1p(value)": np.log1p(df_clean[cap_feat]),
            }
        )
        fig_box = px.box(
            box_df,
            x="Class",
            y="log1p(value)",
            color="Class",
            title=cap_feat,
            color_discrete_map={"Ham": "#2E86AB", "Spam": "#D64550"},
        )
        fig_box.update_layout(height=320, showlegend=False)
        col_widget.plotly_chart(fig_box, use_container_width=True)

    st.subheader("Correlation Heatmap (Top Spam-Correlated Features)")
    corrs = df_clean.corr(numeric_only=True)[TARGET_COLUMN].drop(TARGET_COLUMN)
    top_corr_cols = corrs.abs().sort_values(ascending=False).head(12).index.tolist() + [TARGET_COLUMN]
    corr_matrix = df_clean[top_corr_cols].corr()
    fig_corr = px.imshow(
        corr_matrix,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
    )
    fig_corr.update_layout(height=520)
    st.plotly_chart(fig_corr, use_container_width=True)

    with st.expander("Dataset Summary Statistics (df.describe())"):
        st.dataframe(df_clean.describe().T, use_container_width=True, height=320)


def main() -> None:
    ensure_models_ready()
    eval_results = load_eval_results()
    api_key, nim_model = render_sidebar(eval_results)

    tab1, tab2, tab3 = st.tabs(
        [
            "🔍 Email Analyzer & AI Agent",
            "📊 Model Comparison Dashboard",
            "🗂️ Dataset Explorer (EDA)",
        ]
    )

    with tab1:
        render_tab_analyzer(api_key, nim_model)
    with tab2:
        render_tab_models(eval_results)
    with tab3:
        render_tab_eda()


if __name__ == "__main__":
    main()
