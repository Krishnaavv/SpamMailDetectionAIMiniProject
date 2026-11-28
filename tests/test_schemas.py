"""Unit tests for Pydantic v2 input, prediction, and agent response schemas."""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from src.constants import FEATURE_COLUMNS
from src.schemas import (
    AgentAnalysisResponse,
    EmailInput,
    FollowUpResponse,
    SpambaseFeatures,
)


def test_email_input_strips_and_rejects_empty():
    valid = EmailInput(text="  Hello world  ")
    assert valid.text == "Hello world"

    with pytest.raises(ValidationError):
        EmailInput(text="   ")


def test_spambase_features_accepts_canonical_aliases():
    payload = {col: 0.0 for col in FEATURE_COLUMNS}
    payload["word_freq_free"] = 2.5
    payload["char_freq_$"] = 1.25
    payload["char_freq_("] = 0.5
    payload["char_freq_["] = 0.25
    payload["capital_run_length_average"] = 3.0
    payload["capital_run_length_longest"] = 10.0
    payload["capital_run_length_total"] = 45.0

    model = SpambaseFeatures.model_validate(payload)
    as_dict = model.to_feature_dict()
    assert len(as_dict) == 57
    assert as_dict["char_freq_$"] == 1.25
    assert as_dict["char_freq_("] == 0.5
    assert as_dict["char_freq_["] == 0.25
    assert len(model.to_vector()) == 57


@pytest.mark.parametrize(
    "bad_field,bad_value",
    [
        ("word_freq_free", -0.1),
        ("word_freq_free", 105.0),
        ("word_freq_make", float("nan")),
        ("word_freq_make", float("inf")),
        ("char_freq_$", -1.0),
        ("capital_run_length_total", -5.0),
        ("capital_run_length_average", float("nan")),
    ],
)
def test_spambase_features_rejects_invalid_values(bad_field, bad_value):
    payload = {col: 0.0 for col in FEATURE_COLUMNS}
    payload[bad_field] = bad_value
    with pytest.raises(ValidationError):
        SpambaseFeatures.model_validate(payload)


def test_spambase_features_forbids_extra_fields():
    payload = {col: 0.0 for col in FEATURE_COLUMNS}
    payload["unknown_feature"] = 1.0
    with pytest.raises(ValidationError):
        SpambaseFeatures.model_validate(payload)


def test_agent_analysis_response_validation():
    resp = AgentAnalysisResponse(
        verdict="spam",
        ml_label="spam",
        ml_spam_probability=0.94,
        plain_english_verdict="Flagged as spam (94%) due to '$', '!', and 'free'.",
        key_signals=["char_freq_$=2.1", "char_freq_!=3.0"],
        llm_second_opinion_label="spam",
        llm_second_opinion_confidence=0.92,
        llm_second_opinion_reasoning="Contains urgent prize claim cues.",
        agrees_with_ml=True,
        model_used="meta/llama-3.1-8b-instruct",
    )
    assert resp.agrees_with_ml is True
    assert math.isclose(resp.ml_spam_probability, 0.94)

    with pytest.raises(ValidationError):
        AgentAnalysisResponse(
            verdict="unknown",  # type: ignore[arg-type]
            ml_label="spam",
            ml_spam_probability=1.5,
            plain_english_verdict="bad",
            llm_second_opinion_label="spam",
            llm_second_opinion_confidence=0.9,
            llm_second_opinion_reasoning="bad",
            agrees_with_ml=True,
            model_used="test",
        )


def test_followup_response_validation():
    fu = FollowUpResponse(
        answer="The '$' character frequency is high compared to ham emails.",
        referenced_features=["char_freq_$"],
        model_used="meta/llama-3.1-8b-instruct",
    )
    assert fu.referenced_features == ["char_freq_$"]
