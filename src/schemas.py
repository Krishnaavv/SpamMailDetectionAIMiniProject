"""Pydantic v2 schemas for validated feature inputs, ML predictions, and agent outputs."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator

from src.constants import FEATURE_COLUMNS


def _validate_finite_non_negative(value: float, max_val: float | None = None) -> float:
    if not math.isfinite(value):
        raise ValueError("Value must be a finite number (not NaN or Inf).")
    if value < 0.0:
        raise ValueError("Value must be non-negative (>= 0).")
    if max_val is not None and value > max_val:
        raise ValueError(f"Percentage frequency must be <= {max_val}.")
    return float(value)


class EmailInput(BaseModel):
    """Validated raw email text input."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    text: str = Field(
        ...,
        min_length=1,
        max_length=200_000,
        description="Raw email subject and body text to classify.",
    )


class SpambaseFeatures(BaseModel):
    """Strict Pydantic schema for the 57 UCI Spambase features."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    # 48 word frequency features (percentage 0-100)
    word_freq_make: float = Field(0.0, ge=0.0, le=100.0)
    word_freq_address: float = Field(0.0, ge=0.0, le=100.0)
    word_freq_all: float = Field(0.0, ge=0.0, le=100.0)
    word_freq_3d: float = Field(0.0, ge=0.0, le=100.0)
    word_freq_our: float = Field(0.0, ge=0.0, le=100.0)
    word_freq_over: float = Field(0.0, ge=0.0, le=100.0)
    word_freq_remove: float = Field(0.0, ge=0.0, le=100.0)
    word_freq_internet: float = Field(0.0, ge=0.0, le=100.0)
    word_freq_order: float = Field(0.0, ge=0.0, le=100.0)
    word_freq_mail: float = Field(0.0, ge=0.0, le=100.0)
    word_freq_receive: float = Field(0.0, ge=0.0, le=100.0)
    word_freq_will: float = Field(0.0, ge=0.0, le=100.0)
    word_freq_people: float = Field(0.0, ge=0.0, le=100.0)
    word_freq_report: float = Field(0.0, ge=0.0, le=100.0)
    word_freq_addresses: float = Field(0.0, ge=0.0, le=100.0)
    word_freq_free: float = Field(0.0, ge=0.0, le=100.0)
    word_freq_business: float = Field(0.0, ge=0.0, le=100.0)
    word_freq_email: float = Field(0.0, ge=0.0, le=100.0)
    word_freq_you: float = Field(0.0, ge=0.0, le=100.0)
    word_freq_credit: float = Field(0.0, ge=0.0, le=100.0)
    word_freq_your: float = Field(0.0, ge=0.0, le=100.0)
    word_freq_font: float = Field(0.0, ge=0.0, le=100.0)
    word_freq_000: float = Field(0.0, ge=0.0, le=100.0)
    word_freq_money: float = Field(0.0, ge=0.0, le=100.0)
    word_freq_hp: float = Field(0.0, ge=0.0, le=100.0)
    word_freq_hpl: float = Field(0.0, ge=0.0, le=100.0)
    word_freq_george: float = Field(0.0, ge=0.0, le=100.0)
    word_freq_650: float = Field(0.0, ge=0.0, le=100.0)
    word_freq_lab: float = Field(0.0, ge=0.0, le=100.0)
    word_freq_labs: float = Field(0.0, ge=0.0, le=100.0)
    word_freq_telnet: float = Field(0.0, ge=0.0, le=100.0)
    word_freq_857: float = Field(0.0, ge=0.0, le=100.0)
    word_freq_data: float = Field(0.0, ge=0.0, le=100.0)
    word_freq_415: float = Field(0.0, ge=0.0, le=100.0)
    word_freq_85: float = Field(0.0, ge=0.0, le=100.0)
    word_freq_technology: float = Field(0.0, ge=0.0, le=100.0)
    word_freq_1999: float = Field(0.0, ge=0.0, le=100.0)
    word_freq_parts: float = Field(0.0, ge=0.0, le=100.0)
    word_freq_pm: float = Field(0.0, ge=0.0, le=100.0)
    word_freq_direct: float = Field(0.0, ge=0.0, le=100.0)
    word_freq_cs: float = Field(0.0, ge=0.0, le=100.0)
    word_freq_meeting: float = Field(0.0, ge=0.0, le=100.0)
    word_freq_original: float = Field(0.0, ge=0.0, le=100.0)
    word_freq_project: float = Field(0.0, ge=0.0, le=100.0)
    word_freq_re: float = Field(0.0, ge=0.0, le=100.0)
    word_freq_edu: float = Field(0.0, ge=0.0, le=100.0)
    word_freq_table: float = Field(0.0, ge=0.0, le=100.0)
    word_freq_conference: float = Field(0.0, ge=0.0, le=100.0)

    # 6 character frequency features (percentage 0-100), accepting canonical UCI CSV names
    char_freq_semicolon: float = Field(
        0.0,
        ge=0.0,
        le=100.0,
        validation_alias=AliasChoices("char_freq_;", "char_freq_semicolon"),
    )
    char_freq_lparen: float = Field(
        0.0,
        ge=0.0,
        le=100.0,
        validation_alias=AliasChoices("char_freq_(", "char_freq_lparen"),
    )
    char_freq_lbracket: float = Field(
        0.0,
        ge=0.0,
        le=100.0,
        validation_alias=AliasChoices("char_freq_[", "char_freq_lbracket"),
    )
    char_freq_exclamation: float = Field(
        0.0,
        ge=0.0,
        le=100.0,
        validation_alias=AliasChoices("char_freq_!", "char_freq_exclamation"),
    )
    char_freq_dollar: float = Field(
        0.0,
        ge=0.0,
        le=100.0,
        validation_alias=AliasChoices("char_freq_$", "char_freq_dollar"),
    )
    char_freq_hash: float = Field(
        0.0,
        ge=0.0,
        le=100.0,
        validation_alias=AliasChoices("char_freq_#", "char_freq_hash"),
    )

    # 3 capital run length features
    capital_run_length_average: float = Field(0.0, ge=0.0)
    capital_run_length_longest: float = Field(0.0, ge=0.0)
    capital_run_length_total: float = Field(0.0, ge=0.0)

    @field_validator("*", mode="after")
    @classmethod
    def check_finite(cls, v: float, info) -> float:
        is_cap = info.field_name.startswith("capital_run_length_")
        return _validate_finite_non_negative(v, max_val=None if is_cap else 100.0)

    def to_feature_dict(self) -> dict[str, float]:
        """Return ordered dict keyed by canonical UCI Spambase column names."""
        alias_map = {
            "char_freq_;": self.char_freq_semicolon,
            "char_freq_(": self.char_freq_lparen,
            "char_freq_[": self.char_freq_lbracket,
            "char_freq_!": self.char_freq_exclamation,
            "char_freq_$": self.char_freq_dollar,
            "char_freq_#": self.char_freq_hash,
        }
        result: dict[str, float] = {}
        for col in FEATURE_COLUMNS:
            if col in alias_map:
                result[col] = float(alias_map[col])
            else:
                result[col] = float(getattr(self, col))
        return result

    def to_vector(self) -> list[float]:
        """Return ordered 57-element float list matching model training columns."""
        return list(self.to_feature_dict().values())


class FeatureContribution(BaseModel):
    """Single feature signal contributing to the spam/ham prediction."""

    feature: str
    display_name: str
    value: float
    contribution: float = Field(
        ...,
        description="Signed impact score (+ pushes toward spam, - pushes toward ham).",
    )
    direction: Literal["spam", "ham"]


class PredictionResult(BaseModel):
    """Structured ML classifier prediction output."""

    label: Literal["spam", "ham"]
    is_spam: bool
    spam_probability: float = Field(..., ge=0.0, le=1.0)
    ham_probability: float = Field(..., ge=0.0, le=1.0)
    confidence: float = Field(..., ge=0.0, le=1.0)
    model_name: str
    top_contributing_features: list[FeatureContribution] = Field(default_factory=list)
    features: dict[str, float] = Field(default_factory=dict)


class AgentAnalysisResponse(BaseModel):
    """Structured LLM agent analysis validated with Pydantic."""

    verdict: Literal["spam", "ham"]
    ml_label: Literal["spam", "ham"]
    ml_spam_probability: float = Field(..., ge=0.0, le=1.0)
    plain_english_verdict: str = Field(..., min_length=1)
    key_signals: list[str] = Field(default_factory=list)
    llm_second_opinion_label: Literal["spam", "ham"]
    llm_second_opinion_confidence: float = Field(..., ge=0.0, le=1.0)
    llm_second_opinion_reasoning: str = Field(..., min_length=1)
    agrees_with_ml: bool
    model_used: str
    used_fallback: bool = False


class FollowUpResponse(BaseModel):
    """Structured response to user follow-up questions about the email."""

    answer: str = Field(..., min_length=1)
    referenced_features: list[str] = Field(default_factory=list)
    model_used: str
    used_fallback: bool = False
