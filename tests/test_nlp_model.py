"""Tests for the TF-IDF NLP spam & phishing classifier and API integration."""

from __future__ import annotations

import json

from starlette.testclient import TestClient

from src.agent import SpamExplanationAgent
from src.api import create_app
from src.nlp_model import (
    NLP_EVAL_RESULTS_PATH,
    TFIDF_MODEL_PATH,
    load_tfidf_bundle,
    predict_email_nlp,
)
from src.schemas import NLPPredictionResult


def test_tfidf_model_artifacts_exist_and_meet_quality_bar():
    assert TFIDF_MODEL_PATH.exists(), "Run `python -m src.nlp_model` first."
    assert NLP_EVAL_RESULTS_PATH.exists(), "Run `python -m src.nlp_model` first."

    bundle = load_tfidf_bundle(TFIDF_MODEL_PATH)
    assert "pipeline" in bundle
    assert "model_name" in bundle

    with open(NLP_EVAL_RESULTS_PATH, "r", encoding="utf-8") as f:
        eval_data = json.load(f)
    assert len(eval_data["models"]) == 3
    best = eval_data["models"][0]
    assert best["f1"] >= 0.98
    assert best["precision"] >= 0.98


def test_predict_email_nlp_spam_phishing_vs_ham():
    phish_email = (
        "Subject: Urgent Account Verification Required\n\n"
        "Your university account password expires within 24 hours. "
        "Click here immediately to verify your account and claim your bonus gift card!"
    )
    ham_email = (
        "Subject: Updated pipeline meeting notes\n\n"
        "Hi team, please find the attached quarterly budget spreadsheet for tomorrow's review meeting."
    )

    phish_res = predict_email_nlp(phish_email)
    ham_res = predict_email_nlp(ham_email)

    assert isinstance(phish_res, NLPPredictionResult)
    assert isinstance(ham_res, NLPPredictionResult)
    assert phish_res.is_spam is True
    assert phish_res.spam_probability > 0.70
    assert ham_res.is_spam is False
    assert ham_res.spam_probability < 0.30
    assert len(phish_res.top_tokens) > 0


def test_api_includes_nlp_prediction():
    app = create_app(agent_factory=lambda model: SpamExplanationAgent(api_key="", model=model))
    client = TestClient(app)

    health = client.get("/health").json()
    assert "nlp_model_name" in health

    resp = client.post(
        "/predict",
        json={"text": "Urgent: verify your account password now to avoid suspension!", "threshold": 0.5},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["nlp_prediction"] is not None
    assert body["nlp_prediction"]["label"] == "spam"
