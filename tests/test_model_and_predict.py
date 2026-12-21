"""Tests for trained model loading, prediction, and test-set F1/precision sanity check."""

from __future__ import annotations

import json

import pytest
from sklearn.metrics import f1_score, precision_score
from sklearn.model_selection import train_test_split

from src.constants import FEATURE_COLUMNS, TARGET_COLUMN
from src.predict import load_model_bundle, predict_email, predict_from_features
from src.preprocessing import load_clean_dataset
from src.schemas import PredictionResult
from src.train import BEST_MODEL_PATH, EVAL_RESULTS_PATH


def test_model_artifacts_exist_and_load():
    assert BEST_MODEL_PATH.exists(), "Run `python -m src.train` before running pytest."
    assert EVAL_RESULTS_PATH.exists(), "Run `python -m src.train` before running pytest."
    bundle = load_model_bundle(BEST_MODEL_PATH)
    assert "pipeline" in bundle
    assert "model_name" in bundle
    assert bundle["feature_columns"] == list(FEATURE_COLUMNS)


def test_predict_email_spam_vs_ham():
    spam_email = (
        "URGENT!! FREE CASH $$$! Click here to receive your $5000 credit prize NOW!! "
        "Make money fast! Reply REMOVE to unsubscribe."
    )
    ham_email = (
        "Hi George, please review the HP Labs 1999 project report and data tables "
        "before our CS conference meeting at 650-857-4150."
    )

    spam_res = predict_email(spam_email)
    ham_res = predict_email(ham_email)

    assert isinstance(spam_res, PredictionResult)
    assert isinstance(ham_res, PredictionResult)
    assert spam_res.is_spam is True
    assert spam_res.spam_probability > 0.65
    assert ham_res.is_spam is False
    assert ham_res.spam_probability < 0.35
    assert len(spam_res.top_contributing_features) > 0


def test_predict_from_features_dict():
    zero_features = {col: 0.0 for col in FEATURE_COLUMNS}
    zero_features["word_freq_george"] = 5.0
    zero_features["word_freq_hp"] = 3.0
    zero_features["capital_run_length_average"] = 1.5
    zero_features["capital_run_length_longest"] = 4.0
    zero_features["capital_run_length_total"] = 12.0

    res = predict_from_features(zero_features)
    assert res.label == "ham"
    assert res.spam_probability + res.ham_probability == pytest.approx(1.0, abs=1e-3)


def test_saved_model_exceeds_minimum_f1_and_precision_on_test_set():
    """Sanity check: saved model must exceed minimum F1 (>= 0.90) and precision (>= 0.90)."""
    df_clean, _ = load_clean_dataset()
    X = df_clean[list(FEATURE_COLUMNS)]
    y = df_clean[TARGET_COLUMN].astype(int)
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=42)

    bundle = load_model_bundle(BEST_MODEL_PATH)
    y_pred = bundle["pipeline"].predict(X_test)
    f1 = f1_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)

    assert f1 >= 0.90, f"Test F1 dropped below threshold: {f1:.4f}"
    assert prec >= 0.90, f"Test Spam Precision dropped below threshold: {prec:.4f}"

    with open(EVAL_RESULTS_PATH, "r", encoding="utf-8") as f:
        eval_data = json.load(f)
    assert len(eval_data["models"]) == 7


def test_threshold_controls_spam_decision_and_tree_contributions():
    borderline_email = "Free report on technology conference in 1999."
    low_thresh = predict_email(borderline_email, threshold=0.05)
    high_thresh = predict_email(borderline_email, threshold=0.99)

    assert low_thresh.is_spam is True
    assert low_thresh.threshold == 0.05
    assert high_thresh.is_spam is False
    assert high_thresh.threshold == 0.99
    assert low_thresh.spam_probability == high_thresh.spam_probability
    assert len(low_thresh.top_contributing_features) > 0
