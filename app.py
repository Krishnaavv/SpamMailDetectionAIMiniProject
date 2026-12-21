"""Streamlit UI for the Mail Triage Workbench (Agentic Spam & Phishing Detection)."""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.agent import DEFAULT_NIM_MODEL, SpamExplanationAgent
from src.batch import (
    batch_summary_to_csv,
    batch_summary_to_dataframe,
    batch_summary_to_json,
    scan_email_records,
)
from src.constants import CAPITAL_RUN_COLS, FEATURE_COLUMNS, TARGET_COLUMN
from src.email_parser import parse_raw_or_eml
from src.feedback import load_feedback_stats, record_feedback
from src.modern_signals import assess_modern_risk, render_highlighted_email_html
from src.nlp_model import NLP_EVAL_RESULTS_PATH, TFIDF_MODEL_PATH, predict_email_nlp
from src.predict import load_model_bundle
from src.preprocessing import DEFAULT_DATA_CSV, load_clean_dataset
from src.train import BEST_MODEL_PATH, EVAL_RESULTS_PATH, train_and_evaluate

BG_PAPER = "#F7F6F2"
SURFACE_PANEL = "#FAF9F6"
BORDER_SUBTLE = "#DEDAD0"
INK_PRIMARY = "#1B1B18"
INK_MUTED = "#595954"
ACCENT_PRIMARY = "#1E4D7B"
ALERT_SPAM = "#7A2E2E"
ALERT_WARN = "#8A5A1E"

SAMPLE_SPAM = """Subject: URGENT!! CLAIM YOUR FREE $5,000 CASH PRIZE NOW!!!

CONGRATULATIONS! You have been selected to receive a FREE $5,000 credit reward!
Make money fast with our exclusive internet business order, 000s of people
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
    page_title="Mail Triage Workbench",
    layout="wide",
)


def inject_editorial_styles() -> None:
    """Apply restrained editorial typography, single-accent palette, and 6px radius."""
    st.markdown(
        f"""
        <style>
        html, body, [data-testid="stAppViewContainer"] {{
            background-color: {BG_PAPER};
            color: {INK_PRIMARY};
            font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
            font-size: 15px;
            line-height: 1.55;
        }}
        [data-testid="stSidebar"] {{
            background-color: #EFECE6;
            border-right: 1px solid {BORDER_SUBTLE};
        }}
        h1, h2, h3, [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2 {{
            font-family: Georgia, "Times New Roman", serif;
            color: {INK_PRIMARY};
            letter-spacing: -0.01em;
            font-weight: 600;
        }}
        h1 {{ font-size: 1.75rem; margin-bottom: 0.4rem; }}
        h2 {{ font-size: 1.32rem; margin-top: 1.1rem; margin-bottom: 0.35rem; }}
        h3 {{ font-size: 1.08rem; margin-top: 0.9rem; margin-bottom: 0.3rem; }}
        .stMarkdown p, [data-testid="stCaptionContainer"] p {{
            max-width: 72ch;
            text-align: left;
        }}
        .block-container {{
            padding-top: 2rem;
            padding-bottom: 2.5rem;
        }}
        /* Consistent modest 6px radius without shadows or hover scaling */
        .stButton > button,
        .stDownloadButton > button,
        .stTextArea textarea,
        .stTextInput input,
        .stSelectbox > div > div,
        [data-testid="stFileUploader"] section,
        [data-testid="stExpander"],
        [data-testid="stAlert"],
        [data-testid="stDataFrame"] {{
            border-radius: 6px !important;
            box-shadow: none !important;
            transition: border-color 0.15s ease, background-color 0.15s ease !important;
        }}
        .stButton > button,
        .stDownloadButton > button {{
            border: 1px solid {BORDER_SUBTLE};
            background-color: {SURFACE_PANEL};
            color: {INK_PRIMARY};
            font-weight: 500;
        }}
        .stButton > button[kind="primary"] {{
            background-color: {ACCENT_PRIMARY};
            border-color: {ACCENT_PRIMARY};
            color: #FAF9F6;
        }}
        .stButton > button:hover,
        .stDownloadButton > button:hover {{
            border-color: {ACCENT_PRIMARY};
            transform: none !important;
        }}
        .stButton > button[kind="primary"]:hover {{
            background-color: #163B5E;
            border-color: #163B5E;
        }}
        button:focus-visible,
        input:focus-visible,
        textarea:focus-visible,
        select:focus-visible {{
            outline: 2px solid {ACCENT_PRIMARY} !important;
            outline-offset: 2px !important;
        }}
        [data-testid="stExpander"] {{
            background-color: {SURFACE_PANEL};
            border: 1px solid {BORDER_SUBTLE};
        }}
        [data-baseweb="tab-list"] {{
            gap: 1.2rem;
            border-bottom: 1px solid {BORDER_SUBTLE};
        }}
        [data-baseweb="tab"] {{
            padding-left: 0.2rem;
            padding-right: 0.2rem;
            font-weight: 500;
            color: {INK_MUTED};
        }}
        [aria-selected="true"] {{
            color: {ACCENT_PRIMARY} !important;
            border-bottom-color: {ACCENT_PRIMARY} !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _style_plotly(fig: go.Figure, height: int | None = None) -> go.Figure:
    layout_kwargs: dict = {
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": SURFACE_PANEL,
        "font": {"family": "Segoe UI, Helvetica Neue, Arial, sans-serif", "color": INK_PRIMARY, "size": 12},
        "title_font": {"family": "Georgia, Times New Roman, serif", "color": INK_PRIMARY, "size": 15},
    }
    if height is not None:
        layout_kwargs["height"] = height
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(gridcolor="#E7E3DA", zerolinecolor=BORDER_SUBTLE)
    fig.update_yaxes(gridcolor="#E7E3DA", zerolinecolor=BORDER_SUBTLE)
    return fig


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
        with st.spinner("Trained model not found or incompatible. Training ML models..."):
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
def load_nlp_eval_results() -> dict:
    if not NLP_EVAL_RESULTS_PATH.exists():
        return {}
    with open(NLP_EVAL_RESULTS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_eda_data() -> tuple[pd.DataFrame, dict]:
    return load_clean_dataset(DEFAULT_DATA_CSV)


def build_probability_gauge(spam_prob: float, threshold: float = 0.5) -> go.Figure:
    pct = spam_prob * 100.0
    thresh_pct = threshold * 100.0
    bar_color = ALERT_SPAM if spam_prob >= threshold else ACCENT_PRIMARY
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=pct,
            number={"suffix": "%", "font": {"size": 34, "color": INK_PRIMARY}},
            title={"text": f"Spam Probability (Cutoff: {thresh_pct:.0f}%)", "font": {"size": 16}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": INK_MUTED},
                "bar": {"color": bar_color},
                "bgcolor": SURFACE_PANEL,
                "borderwidth": 1,
                "bordercolor": BORDER_SUBTLE,
                "steps": [
                    {"range": [0, max(15.0, thresh_pct - 15.0)], "color": "#E9EFF4"},
                    {"range": [max(15.0, thresh_pct - 15.0), min(85.0, thresh_pct + 15.0)], "color": "#F5EFE0"},
                    {"range": [min(85.0, thresh_pct + 15.0), 100], "color": "#F2E4E4"},
                ],
                "threshold": {
                    "line": {"color": INK_PRIMARY, "width": 3},
                    "thickness": 0.85,
                    "value": thresh_pct,
                },
            },
        )
    )
    fig.update_layout(margin=dict(l=20, r=20, t=50, b=10))
    return _style_plotly(fig, height=260)


def render_sidebar(eval_results: dict) -> tuple[str, str, float]:
    st.sidebar.title("Mail Triage Workbench")
    st.sidebar.caption(
        "Dual-engine spam and phishing inspection combining UCI Spambase ML, "
        "TF-IDF NLP, and NVIDIA NIM explanations."
    )

    if eval_results:
        best_name = eval_results.get("best_model", "N/A")
        best_metrics = next(
            (m for m in eval_results.get("models", []) if m["model"] == best_name),
            None,
        )
        st.sidebar.subheader("Classical ML Engine")
        st.sidebar.write(f"**{best_name}** (UCI Spambase)")
        if best_metrics:
            c1, c2 = st.sidebar.columns(2)
            c1.metric("Spam Precision", f"{best_metrics['precision']:.2%}")
            c2.metric("F1 Score", f"{best_metrics['f1']:.2%}")
            c3, c4 = st.sidebar.columns(2)
            c3.metric("ROC-AUC", f"{best_metrics['roc_auc']:.4f}")
            c4.metric("Accuracy", f"{best_metrics['accuracy']:.2%}")

    nlp_eval = load_nlp_eval_results()
    if nlp_eval:
        nlp_best = nlp_eval.get("best_model", "N/A")
        nlp_m = next((m for m in nlp_eval.get("models", []) if m["model"] == nlp_best), None)
        st.sidebar.subheader("NLP Engine")
        st.sidebar.write(f"**{nlp_best}**")
        if nlp_m:
            n1, n2 = st.sidebar.columns(2)
            n1.metric("NLP Precision", f"{nlp_m['precision']:.2%}")
            n2.metric("NLP F1", f"{nlp_m['f1']:.2%}")

    st.sidebar.divider()
    st.sidebar.subheader("Decision Policy")
    threshold = st.sidebar.slider(
        "Spam Threshold",
        min_value=0.10,
        max_value=0.95,
        value=0.50,
        step=0.05,
        help="Raise above 0.50 to minimize false positives on legitimate mail.",
    )
    if threshold >= 0.70:
        st.sidebar.caption("Mode: Strict (prioritizes low false positives)")
    elif threshold <= 0.35:
        st.sidebar.caption("Mode: Aggressive (prioritizes high spam recall)")
    else:
        st.sidebar.caption("Mode: Balanced (default 0.50 cutoff)")

    st.sidebar.divider()
    st.sidebar.subheader("NVIDIA NIM Agent")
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
        help="Optional. Enter your nvapi-... key for live NIM tool-calling.",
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
        st.sidebar.caption(f"Status: Live NIM active (`{nim_model}`)")
    else:
        st.sidebar.caption("Status: Offline rule-based fallback active")

    return api_key.strip(), nim_model, float(threshold)


def render_tab_analyzer(api_key: str, nim_model: str, threshold: float) -> None:
    st.header("Email Analyzer and Agent Verdict")
    st.write(
        "Paste an email or upload an `.eml` or `.txt` file below. The system extracts the 57 UCI "
        "Spambase features, scores modern text n-grams, inspects header and URL signals, and asks the "
        "NIM agent for a plain-English verdict."
    )

    if "email_input_text" not in st.session_state:
        st.session_state.email_input_text = SAMPLE_SPAM
    if "analysis_state" not in st.session_state:
        st.session_state.analysis_state = None
    if "followup_history" not in st.session_state:
        st.session_state.followup_history = []
    if "last_uploaded_file_sig" not in st.session_state:
        st.session_state.last_uploaded_file_sig = None

    uploaded_file = st.file_uploader(
        "Upload an email file (.eml or .txt)",
        type=["eml", "txt"],
        help="Extracts headers (From, Reply-To, Subject), body text, attachments, and defanged URLs.",
    )
    if uploaded_file is not None:
        file_sig = (uploaded_file.name, uploaded_file.size)
        if st.session_state.last_uploaded_file_sig != file_sig:
            raw_bytes = uploaded_file.getvalue()
            st.session_state.email_input_text = raw_bytes.decode("utf-8", errors="replace")
            st.session_state.last_uploaded_file_sig = file_sig
            st.session_state.analysis_state = None
            st.session_state.followup_history = []

    b1, b2, b3, _ = st.columns([1.3, 1.3, 0.9, 4.0])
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
        "Raw Email or .eml Content",
        key="email_input_text",
        height=190,
        placeholder="Paste email subject and body (or full .eml headers and body) here...",
    )

    if st.button("Analyze Email", type="primary"):
        if not email_text.strip():
            st.error("Enter or paste email content before running analysis.")
            return
        if not BEST_MODEL_PATH.exists():
            st.error("Trained model not found. Run `python -m src.train` first.")
            return

        with st.spinner("Parsing email, extracting features, scoring models, and querying agent..."):
            parsed_text, sec_signals = parse_raw_or_eml(email_text)
            agent = SpamExplanationAgent(api_key=api_key, model=nim_model)
            prediction, analysis = agent.analyze_email(
                parsed_text,
                threshold=threshold,
                security_signals=sec_signals,
            )
            nlp_pred = (
                predict_email_nlp(parsed_text, threshold=threshold)
                if TFIDF_MODEL_PATH.exists()
                else None
            )
            effective_prob = (
                max(prediction.spam_probability, nlp_pred.spam_probability)
                if nlp_pred is not None
                else prediction.spam_probability
            )
            modern_risk = assess_modern_risk(
                parsed_text,
                ml_spam_probability=effective_prob,
                threshold=threshold,
                security_signals=sec_signals,
            )
            st.session_state.analysis_state = {
                "email_text": parsed_text,
                "prediction": prediction,
                "nlp_prediction": nlp_pred,
                "analysis": analysis,
                "security_signals": sec_signals,
                "modern_risk": modern_risk,
            }
            st.session_state.followup_history = []

    state = st.session_state.analysis_state
    if not state:
        st.caption(
            "No active inspection yet. Select Analyze Email above to run the classical ML, "
            "TF-IDF NLP, and header security checks."
        )
        return

    pred = state["prediction"]
    nlp_pred = state.get("nlp_prediction")
    analysis = state["analysis"]
    sec_signals = state.get("security_signals")
    modern_risk = state.get("modern_risk")

    st.divider()
    if analysis.used_fallback and analysis.fallback_reason and analysis.fallback_reason.startswith("NIM"):
        st.warning(f"Live NVIDIA NIM unavailable; switched to deterministic fallback ({analysis.fallback_reason}).")

    left_col, right_col = st.columns([1.1, 1.6])

    with left_col:
        st.plotly_chart(
            build_probability_gauge(pred.spam_probability, threshold=pred.threshold),
            use_container_width=True,
        )
        if pred.is_spam:
            st.error(f"### ML Verdict: SPAM ({pred.spam_probability:.1%} >= {pred.threshold:.0%})")
        else:
            st.success(f"### ML Verdict: HAM ({pred.ham_probability:.1%} legitimate)")
        st.caption(f"Classifier: `{pred.model_name}` | Threshold: `{pred.threshold:.2f}`")

    with right_col:
        st.subheader("Agent Plain-English Verdict")
        st.info(analysis.plain_english_verdict)

        m1, m2, m3 = st.columns(3)
        m1.metric("Spambase ML", analysis.ml_label.upper(), f"{analysis.ml_spam_probability:.1%} spam")
        m2.metric(
            "Second Opinion",
            analysis.llm_second_opinion_label.upper(),
            f"{analysis.llm_second_opinion_confidence:.0%} conf.",
        )
        m3.metric(
            "ML Agreement",
            "Agree" if analysis.agrees_with_ml else "Disagree",
            "Rule-Based" if analysis.used_fallback else "Live NIM",
        )

        if modern_risk is not None:
            r1, r2, r3 = st.columns(3)
            r1.metric("Combined Risk Tier", modern_risk.risk_tier)
            r2.metric("Phishing Heuristic", f"{modern_risk.modern_risk_score:.0%}")
            r3.metric("Combined Risk", f"{modern_risk.combined_risk_score:.0%}")
            if modern_risk.matched_categories:
                st.caption(f"Matched Threat Categories: {', '.join(modern_risk.matched_categories)}")

        if nlp_pred is not None:
            n1, n2 = st.columns(2)
            n1.metric(
                "TF-IDF NLP Verdict",
                nlp_pred.label.upper(),
                f"{nlp_pred.spam_probability:.1%} spam",
            )
            n2.metric("NLP Model", nlp_pred.model_name.replace("TF-IDF + ", ""))

        st.markdown(f"**Second-Opinion Reasoning:** {analysis.llm_second_opinion_reasoning}")
        if analysis.key_signals:
            st.markdown("**Key Signals Identified:**")
            for sig in analysis.key_signals:
                st.markdown(f"- {sig}")

    if modern_risk is not None and (modern_risk.matched_phrases or pred.top_contributing_features):
        spam_words = [
            c.feature.replace("word_freq_", "")
            for c in pred.top_contributing_features
            if c.direction == "spam" and c.value > 0 and c.feature.startswith("word_freq_")
        ]
        with st.expander("Inline Phishing and Spam Signal Highlighting"):
            st.markdown(
                render_highlighted_email_html(
                    state["email_text"],
                    matched_phrases=modern_risk.matched_phrases,
                    extra_keywords=spam_words,
                ),
                unsafe_allow_html=True,
            )

    if sec_signals and (
        sec_signals.is_eml
        or sec_signals.urls_found > 0
        or sec_signals.has_attachments
        or sec_signals.risk_flags
    ):
        with st.expander("Header, Attachment, and Defanged URL Inspection", expanded=bool(sec_signals.risk_flags)):
            s1, s2, s3 = st.columns(3)
            s1.metric("Format Detected", ".EML" if sec_signals.is_eml else "Raw Text")
            s2.metric("URLs Found", sec_signals.urls_found)
            s3.metric("Risk Flags", len(sec_signals.risk_flags))
            if sec_signals.sender or sec_signals.reply_to:
                st.write(f"**From:** `{sec_signals.sender or 'N/A'}` | **Reply-To:** `{sec_signals.reply_to or 'N/A'}`")
            if sec_signals.attachment_names:
                st.write(f"**Attachments:** {', '.join(f'`{a}`' for a in sec_signals.attachment_names)}")
            if sec_signals.risk_flags:
                st.warning("\n".join(f"- {flag}" for flag in sec_signals.risk_flags))
            if sec_signals.defanged_urls:
                st.markdown("**Defanged URLs (Safe Preview):**")
                for url in sec_signals.defanged_urls:
                    st.code(url, language=None)

    if modern_risk is not None:
        st.subheader("Verdict Feedback Log")
        fb1, fb2, fb3, fb4 = st.columns([1.2, 1.4, 1.4, 2.0])
        if fb1.button("Confirm Verdict", use_container_width=True):
            record_feedback(
                state["email_text"],
                "confirm",
                pred.label,
                pred.spam_probability,
                pred.threshold,
                modern_risk.risk_tier,
            )
            st.success("Confirmation logged.")
        if fb2.button("Flag False Positive", use_container_width=True):
            record_feedback(
                state["email_text"],
                "false_positive",
                pred.label,
                pred.spam_probability,
                pred.threshold,
                modern_risk.risk_tier,
            )
            st.info("Logged as False Positive for review.")
        if fb3.button("Flag Missed Spam", use_container_width=True):
            record_feedback(
                state["email_text"],
                "false_negative",
                pred.label,
                pred.spam_probability,
                pred.threshold,
                modern_risk.risk_tier,
            )
            st.info("Logged as Missed Spam for review.")
        fb_stats = load_feedback_stats()
        fb4.caption(
            f"Feedback log: {fb_stats['total']} total "
            f"({fb_stats['confirm']} confirmed, {fb_stats['false_positive']} FP, {fb_stats['false_negative']} FN)"
        )

    st.subheader("Top Contributing Spambase Features (Tree-Path Impact)")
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
        color_discrete_map={"Pushes Spam": ALERT_SPAM, "Pushes Ham": ACCENT_PRIMARY},
    )
    fig_contrib.update_layout(margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(_style_plotly(fig_contrib, height=340), use_container_width=True)

    if nlp_pred is not None and nlp_pred.top_tokens:
        with st.expander("Top Contributing TF-IDF N-Gram Tokens (NLP Model)"):
            tok_df = pd.DataFrame(
                [
                    {
                        "N-Gram Token": t.token,
                        "TF-IDF Weight": t.tfidf_weight,
                        "Contribution": t.contribution,
                        "Direction": "Pushes Spam" if t.direction == "spam" else "Pushes Ham",
                    }
                    for t in nlp_pred.top_tokens
                ]
            ).sort_values("Contribution", ascending=True)
            fig_tok = px.bar(
                tok_df,
                x="Contribution",
                y="N-Gram Token",
                color="Direction",
                orientation="h",
                hover_data=["TF-IDF Weight"],
                color_discrete_map={"Pushes Spam": ALERT_SPAM, "Pushes Ham": ACCENT_PRIMARY},
            )
            fig_tok.update_layout(margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(_style_plotly(fig_tok, height=300), use_container_width=True)

    with st.expander("Inspect Extracted 57-Feature Spambase Vector"):
        feat_df = pd.DataFrame(
            [{"feature": k, "value": v} for k, v in pred.features.items()]
        )
        st.dataframe(feat_df, use_container_width=True, height=280)

    st.subheader("Follow-Up Questions")
    for turn in st.session_state.followup_history:
        with st.chat_message(turn["role"]):
            st.write(turn["content"])

    with st.form("followup_form", clear_on_submit=True):
        followup_q = st.text_input(
            "Ask about this verdict",
            placeholder="e.g., Why did '$' and 'free' raise the spam probability?",
        )
        submitted = st.form_submit_button("Ask Agent")

    if submitted and followup_q.strip():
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
    st.header("Model Comparison and Evaluation")
    if not eval_results:
        st.warning("No evaluation results found. Run `python -m src.train` first.")
        return

    models = eval_results["models"]
    stats = eval_results["dataset_stats"]

    k1, k2, k3, k4 = st.columns(4)
    best = models[0]
    k1.metric("Selected Classical Model", best["model"])
    k2.metric("Test F1 Score", f"{best['f1']:.4f}")
    k3.metric("Spam Precision", f"{best['precision']:.4f}")
    k4.metric("Train / Test Rows", f"{stats['train_rows']} / {stats['test_rows']}")

    st.info(
        "Evaluation prioritizes Spam Precision because false positives (routing legitimate mail to spam) "
        "impose a higher cost on users than an occasional missed spam message."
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
                "PR-AUC": m.get("pr_auc"),
                "5-Fold CV F1": m["cv_f1_mean"],
                "Best Hyperparameters": json.dumps(m["best_params"]),
            }
            for m in models
        ]
    )
    st.dataframe(table_df, use_container_width=True, hide_index=True)

    c1, c2 = st.columns([1.3, 1.0])
    with c1:
        curve_tab_roc, curve_tab_pr = st.tabs(["ROC Curves", "Precision-Recall Curves"])
        with curve_tab_roc:
            fig_roc = go.Figure()
            for idx, m in enumerate(models):
                line_color = ACCENT_PRIMARY if idx == 0 else None
                fig_roc.add_trace(
                    go.Scatter(
                        x=m["roc_fpr"],
                        y=m["roc_tpr"],
                        mode="lines",
                        line=dict(color=line_color, width=2.5 if idx == 0 else 1.5),
                        name=f"{m['model']} (AUC={m['roc_auc']:.4f})",
                    )
                )
            fig_roc.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    mode="lines",
                    line=dict(dash="dash", color=INK_MUTED),
                    name="Random Baseline",
                )
            )
            fig_roc.update_layout(
                xaxis_title="False Positive Rate",
                yaxis_title="True Positive Rate",
                margin=dict(l=20, r=20, t=20, b=20),
            )
            st.plotly_chart(_style_plotly(fig_roc, height=400), use_container_width=True)

        with curve_tab_pr:
            has_pr = any("pr_precision" in m and "pr_recall" in m for m in models)
            if has_pr:
                fig_pr = go.Figure()
                for idx, m in enumerate(models):
                    if "pr_precision" in m and "pr_recall" in m:
                        pr_auc_val = m.get("pr_auc", 0.0)
                        line_color = ACCENT_PRIMARY if idx == 0 else None
                        fig_pr.add_trace(
                            go.Scatter(
                                x=m["pr_recall"],
                                y=m["pr_precision"],
                                mode="lines",
                                line=dict(color=line_color, width=2.5 if idx == 0 else 1.5),
                                name=f"{m['model']} (PR-AUC={pr_auc_val:.4f})",
                            )
                        )
                fig_pr.update_layout(
                    xaxis_title="Recall",
                    yaxis_title="Spam Precision",
                    margin=dict(l=20, r=20, t=20, b=20),
                )
                st.plotly_chart(_style_plotly(fig_pr, height=400), use_container_width=True)
            else:
                st.info("Run `python -m src.train` to generate Precision-Recall curve metrics.")

    with c2:
        st.subheader("Confusion Matrix")
        selected_name = st.selectbox("Select Model", [m["model"] for m in models])
        selected = next(m for m in models if m["model"] == selected_name)
        cm = np.array(selected["confusion_matrix"])
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            x=["Pred Ham (0)", "Pred Spam (1)"],
            y=["Actual Ham (0)", "Actual Spam (1)"],
            color_continuous_scale=[[0.0, "#F7F6F2"], [1.0, ACCENT_PRIMARY]],
        )
        fig_cm.update_layout(margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(_style_plotly(fig_cm, height=360), use_container_width=True)
        fp = int(cm[0][1])
        fn = int(cm[1][0])
        st.caption(f"False positives (ham flagged as spam): **{fp}** | False negatives: **{fn}**")

    sweep = selected.get("threshold_sweep")
    if sweep:
        st.subheader(f"Decision Threshold Trade-Off ({selected_name})")
        sweep_df = pd.DataFrame(sweep)
        t_col1, t_col2 = st.columns([1.4, 1.0])
        with t_col1:
            fig_sweep = go.Figure()
            fig_sweep.add_trace(
                go.Scatter(
                    x=sweep_df["threshold"],
                    y=sweep_df["precision"],
                    mode="lines+markers",
                    line=dict(color=ACCENT_PRIMARY, width=2.2),
                    name="Spam Precision",
                )
            )
            fig_sweep.add_trace(
                go.Scatter(
                    x=sweep_df["threshold"],
                    y=sweep_df["recall"],
                    mode="lines+markers",
                    line=dict(color=ALERT_SPAM, width=2.0),
                    name="Recall",
                )
            )
            fig_sweep.add_trace(
                go.Scatter(
                    x=sweep_df["threshold"],
                    y=sweep_df["f1"],
                    mode="lines+markers",
                    line=dict(color=INK_MUTED, width=1.8, dash="dot"),
                    name="F1 Score",
                )
            )
            fig_sweep.update_layout(
                xaxis_title="Spam Probability Threshold",
                yaxis_title="Score",
                margin=dict(l=20, r=20, t=20, b=20),
            )
            st.plotly_chart(_style_plotly(fig_sweep, height=320), use_container_width=True)
        with t_col2:
            st.dataframe(
                sweep_df[["threshold", "precision", "recall", "false_positives", "false_negatives"]],
                use_container_width=True,
                hide_index=True,
                height=320,
            )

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
            color_discrete_sequence=[ACCENT_PRIMARY],
        )
        st.plotly_chart(_style_plotly(fig_rf, height=420), use_container_width=True)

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
            color_discrete_map={"Spam (+)": ALERT_SPAM, "Ham (-)": ACCENT_PRIMARY},
        )
        st.plotly_chart(_style_plotly(fig_lr, height=420), use_container_width=True)

    nlp_eval = load_nlp_eval_results()
    if nlp_eval:
        st.divider()
        st.subheader("TF-IDF NLP Benchmark (Enron-Spam and University Phishing Corpus)")
        nlp_stats = nlp_eval.get("dataset_stats", {})
        st.caption(
            f"Corpus: {nlp_stats.get('clean_rows', 0):,} deduplicated emails "
            f"({nlp_stats.get('train_rows', 0):,} train / {nlp_stats.get('test_rows', 0):,} test) | "
            f"Selected NLP model: **{nlp_eval.get('best_model', 'N/A')}**"
        )
        nlp_df = pd.DataFrame(
            [
                {
                    "Model": m["model"],
                    "Accuracy": m["accuracy"],
                    "Spam Precision": m["precision"],
                    "Recall": m["recall"],
                    "F1 Score": m["f1"],
                    "ROC-AUC": m["roc_auc"],
                    "PR-AUC": m.get("pr_auc"),
                    "3-Fold CV F1": m["cv_f1_mean"],
                }
                for m in nlp_eval.get("models", [])
            ]
        )
        st.dataframe(nlp_df, use_container_width=True, hide_index=True)


def render_tab_eda() -> None:
    st.header("UCI Spambase Dataset Explorer")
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
            color_discrete_map={"Ham (0)": ACCENT_PRIMARY, "Spam (1)": ALERT_SPAM},
        )
        fig_dist.update_layout(showlegend=False)
        st.plotly_chart(_style_plotly(fig_dist, height=360), use_container_width=True)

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
                color_discrete_map={"Ham (0)": ACCENT_PRIMARY, "Spam (1)": ALERT_SPAM},
            )
            st.plotly_chart(_style_plotly(fig_sep, height=360), use_container_width=True)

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
            color_discrete_map={"Ham": ACCENT_PRIMARY, "Spam": ALERT_SPAM},
        )
        fig_box.update_layout(showlegend=False)
        col_widget.plotly_chart(_style_plotly(fig_box, height=320), use_container_width=True)

    st.subheader("Correlation Heatmap (Top Spam-Correlated Features)")
    corrs = df_clean.corr(numeric_only=True)[TARGET_COLUMN].drop(TARGET_COLUMN)
    top_corr_cols = corrs.abs().sort_values(ascending=False).head(12).index.tolist() + [TARGET_COLUMN]
    corr_matrix = df_clean[top_corr_cols].corr()
    fig_corr = px.imshow(
        corr_matrix,
        text_auto=".2f",
        color_continuous_scale=[[0.0, ACCENT_PRIMARY], [0.5, SURFACE_PANEL], [1.0, ALERT_SPAM]],
        zmin=-1,
        zmax=1,
    )
    st.plotly_chart(_style_plotly(fig_corr, height=520), use_container_width=True)

    with st.expander("Dataset Summary Statistics (df.describe())"):
        st.dataframe(df_clean.describe().T, use_container_width=True, height=320)


def render_tab_batch(threshold: float) -> None:
    st.header("Batch Email Scanner and Audit Export")
    st.write(
        "Upload a `.csv` containing email text or multiple `.eml` / `.txt` files to classify them "
        f"in bulk at the active spam threshold (`{threshold:.2f}`), assign modern phishing risk tiers, "
        "and export a downloadable audit report."
    )

    if "batch_summary" not in st.session_state:
        st.session_state.batch_summary = None

    mode = st.radio(
        "Batch Input Source",
        options=["Upload CSV File", "Upload Multiple .eml / .txt Files"],
        horizontal=True,
    )

    records_to_scan: list[dict[str, str]] = []
    if mode == "Upload CSV File":
        csv_file = st.file_uploader("Select CSV file", type=["csv"], key="batch_csv_uploader")
        if csv_file is not None:
            df_in = pd.read_csv(csv_file)
            st.caption(f"Loaded CSV with {len(df_in)} rows and {len(df_in.columns)} columns.")
            cols = list(df_in.columns)
            default_text_idx = next(
                (i for i, c in enumerate(cols) if c.lower() in {"text", "email", "body", "message", "content"}),
                0,
            )
            c1, c2 = st.columns(2)
            text_col = c1.selectbox("Email Text Column", options=cols, index=default_text_idx)
            id_col = c2.selectbox("Optional ID Column", options=["<Row Index>"] + cols, index=0)

            for idx, row in df_in.head(500).iterrows():
                txt = str(row.get(text_col, "")).strip()
                if not txt or txt.lower() == "nan":
                    continue
                row_id = str(row[id_col]) if id_col != "<Row Index>" else f"row-{idx + 1}"
                records_to_scan.append({"id": row_id, "text": txt})
    else:
        multi_files = st.file_uploader(
            "Select .eml or .txt files",
            type=["eml", "txt"],
            accept_multiple_files=True,
            key="batch_multi_uploader",
        )
        if multi_files:
            for uf in multi_files[:500]:
                txt = uf.getvalue().decode("utf-8", errors="replace").strip()
                if txt:
                    records_to_scan.append({"id": uf.name, "text": txt})

    if st.button("Run Batch Scan", type="primary", disabled=not bool(records_to_scan)):
        with st.spinner(f"Scanning {len(records_to_scan)} email(s)..."):
            st.session_state.batch_summary = scan_email_records(records_to_scan, threshold=threshold)

    summary = st.session_state.batch_summary
    if summary is None or summary.total_scanned == 0:
        if not records_to_scan:
            st.caption("Upload a CSV or select one or more .eml/.txt files above to enable Run Batch Scan.")
        return

    st.divider()
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Emails Scanned", summary.total_scanned)
    k2.metric("ML Spam Flagged", summary.spam_count, f"{summary.ham_count} ham")
    k3.metric("High Risk Tier", summary.high_risk_count, f"{summary.suspicious_count} suspicious")
    k4.metric("Avg Spam Probability", f"{summary.avg_spam_probability:.1%}")

    tier_df = pd.DataFrame(
        {
            "Risk Tier": ["Safe", "Suspicious", "High Risk"],
            "Count": [summary.safe_count, summary.suspicious_count, summary.high_risk_count],
        }
    )
    fig_tier = px.bar(
        tier_df,
        x="Risk Tier",
        y="Count",
        color="Risk Tier",
        text="Count",
        title="Batch Risk Tier Breakdown",
        color_discrete_map={"Safe": ACCENT_PRIMARY, "Suspicious": ALERT_WARN, "High Risk": ALERT_SPAM},
    )
    fig_tier.update_layout(showlegend=False)
    st.plotly_chart(_style_plotly(fig_tier, height=300), use_container_width=True)

    df_out = batch_summary_to_dataframe(summary)
    tier_filter = st.multiselect(
        "Filter Results by Risk Tier",
        options=["High Risk", "Suspicious", "Safe"],
        default=["High Risk", "Suspicious", "Safe"],
    )
    filtered_df = df_out[df_out["risk_tier"].isin(tier_filter)]
    st.dataframe(filtered_df, use_container_width=True, hide_index=True)

    d1, d2, _ = st.columns([1.2, 1.2, 3.0])
    d1.download_button(
        "Download Audit CSV",
        data=batch_summary_to_csv(summary),
        file_name="spam_batch_audit.csv",
        mime="text/csv",
        use_container_width=True,
    )
    d2.download_button(
        "Download Audit JSON",
        data=batch_summary_to_json(summary),
        file_name="spam_batch_audit.json",
        mime="application/json",
        use_container_width=True,
    )


def main() -> None:
    inject_editorial_styles()
    ensure_models_ready()
    eval_results = load_eval_results()
    api_key, nim_model, threshold = render_sidebar(eval_results)

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Email Analyzer",
            "Model Benchmarks",
            "Dataset Explorer",
            "Batch Scanner",
        ]
    )

    with tab1:
        render_tab_analyzer(api_key, nim_model, threshold)
    with tab2:
        render_tab_models(eval_results)
    with tab3:
        render_tab_eda()
    with tab4:
        render_tab_batch(threshold)


if __name__ == "__main__":
    main()
