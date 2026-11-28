"""Unit tests for the raw email text -> 57 Spambase feature extractor."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.constants import FEATURE_COLUMNS
from src.features import extract_features, extract_features_dict, extract_features_vector


def test_extract_features_returns_exact_57_canonical_columns():
    text = "FREE cash money! Click here to remove your address $$$"
    feats = extract_features_dict(text)
    assert list(feats.keys()) == list(FEATURE_COLUMNS)
    assert len(feats) == 57


def test_word_frequency_exact_formula():
    # 4 words total: "free", "money", "free", "order" -> free=50%, money=25%, order=25%
    text = "Free money, FREE order!"
    feats = extract_features_dict(text)
    assert feats["word_freq_free"] == pytest.approx(50.0, abs=1e-4)
    assert feats["word_freq_money"] == pytest.approx(25.0, abs=1e-4)
    assert feats["word_freq_order"] == pytest.approx(25.0, abs=1e-4)
    assert feats["word_freq_george"] == 0.0


def test_char_frequency_exact_formula():
    # 10 chars total: "ab!!$$[(;#" -> !=20%, $=20%, [=10%, (=10%, ;=10%, #=10%
    text = "ab!!$$[(;#"
    assert len(text) == 10
    feats = extract_features_dict(text)
    assert feats["char_freq_!"] == pytest.approx(20.0, abs=1e-4)
    assert feats["char_freq_$"] == pytest.approx(20.0, abs=1e-4)
    assert feats["char_freq_["] == pytest.approx(10.0, abs=1e-4)
    assert feats["char_freq_("] == pytest.approx(10.0, abs=1e-4)
    assert feats["char_freq_;"] == pytest.approx(10.0, abs=1e-4)
    assert feats["char_freq_#"] == pytest.approx(10.0, abs=1e-4)


def test_capital_run_length_calculations():
    # Runs: "FREE" (4), "CASH" (4), "AB" (2) -> total=10, longest=4, avg=10/3=3.333333
    text = "FREE cash CASH ab AB"
    feats = extract_features_dict(text)
    assert feats["capital_run_length_total"] == pytest.approx(10.0, abs=1e-4)
    assert feats["capital_run_length_longest"] == pytest.approx(4.0, abs=1e-4)
    assert feats["capital_run_length_average"] == pytest.approx(10.0 / 3.0, abs=1e-4)


def test_no_capitals_yields_zero_capital_runs():
    feats = extract_features_dict("hello george meeting tomorrow")
    assert feats["capital_run_length_total"] == 0.0
    assert feats["capital_run_length_longest"] == 0.0
    assert feats["capital_run_length_average"] == 0.0


def test_empty_or_whitespace_rejected():
    with pytest.raises(ValidationError):
        extract_features("   \n\t  ")


def test_extract_features_vector_length_and_type():
    vec = extract_features_vector("Hello world! Free credit offer $100.")
    assert len(vec) == 57
    assert all(isinstance(v, float) and v >= 0.0 for v in vec)
