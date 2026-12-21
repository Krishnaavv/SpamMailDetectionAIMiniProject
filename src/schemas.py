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
    threshold: float = Field(0.5, ge=0.0, le=1.0)
    model_name: str
    top_contributing_features: list[FeatureContribution] = Field(default_factory=list)
    features: dict[str, float] = Field(default_factory=dict)


class EmailSecuritySignals(BaseModel):
    """Structured header, attachment, and URL security signals from raw or .eml emails."""

    is_eml: bool = False
    subject: str | None = None
    sender: str | None = None
    reply_to: str | None = None
    from_reply_to_mismatch: bool = False
    has_html: bool = False
    has_attachments: bool = False
    attachment_names: list[str] = Field(default_factory=list)
    urls_found: int = Field(0, ge=0)
    defanged_urls: list[str] = Field(default_factory=list)
    suspicious_urls: list[str] = Field(default_factory=list)
    risk_flags: list[str] = Field(default_factory=list)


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
    fallback_reason: str | None = None


class FollowUpResponse(BaseModel):
    """Structured response to user follow-up questions about the email."""

    answer: str = Field(..., min_length=1)
    referenced_features: list[str] = Field(default_factory=list)
    model_used: str
    used_fallback: bool = False


class ModernRiskAssessment(BaseModel):
    """Modern phishing/scam heuristic score complementing 1999 UCI Spambase ML."""

    modern_risk_score: float = Field(..., ge=0.0, le=1.0)
    combined_risk_score: float = Field(..., ge=0.0, le=1.0)
    risk_tier: Literal["Safe", "Suspicious", "High Risk"]
    matched_categories: list[str] = Field(default_factory=list)
    matched_phrases: list[str] = Field(default_factory=list)
    obfuscation_detected: bool = False


class BatchEmailItem(BaseModel):
    """Single input item for batch email scanning."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    id: str = Field(..., min_length=1, max_length=256)
    text: str = Field(..., min_length=1, max_length=200_000)


class BatchEmailResult(BaseModel):
    """Per-email classification and risk audit entry in a batch scan."""

    id: str
    ml_label: Literal["spam", "ham"]
    spam_probability: float = Field(..., ge=0.0, le=1.0)
    modern_risk_score: float = Field(..., ge=0.0, le=1.0)
    combined_risk_score: float = Field(..., ge=0.0, le=1.0)
    risk_tier: Literal["Safe", "Suspicious", "High Risk"]
    urls_found: int = Field(0, ge=0)
    risk_flags_count: int = Field(0, ge=0)
    top_signal: str = ""
    excerpt: str = ""


class BatchScanSummary(BaseModel):
    """Aggregated summary of a batch email scan."""

    total_scanned: int = Field(..., ge=0)
    spam_count: int = Field(..., ge=0)
    ham_count: int = Field(..., ge=0)
    high_risk_count: int = Field(..., ge=0)
    suspicious_count: int = Field(..., ge=0)
    safe_count: int = Field(..., ge=0)
    avg_spam_probability: float = Field(..., ge=0.0, le=1.0)
    threshold: float = Field(0.5, ge=0.0, le=1.0)
    results: list[BatchEmailResult] = Field(default_factory=list)


class PredictRequest(BaseModel):
    """REST API payload for /predict."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    text: str = Field(..., min_length=1, max_length=200_000)
    threshold: float = Field(0.5, ge=0.0, le=1.0)


class AnalyzeRequest(BaseModel):
    """REST API payload for /analyze."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    text: str = Field(..., min_length=1, max_length=200_000)
    threshold: float = Field(0.5, ge=0.0, le=1.0)
    nim_model: str | None = None


class BatchScanRequest(BaseModel):
    """REST API payload for /batch."""

    model_config = ConfigDict(extra="forbid")

    emails: list[BatchEmailItem] = Field(..., min_length=1, max_length=500)
    threshold: float = Field(0.5, ge=0.0, le=1.0)


class FeedbackEntry(BaseModel):
    """Human-in-the-loop verdict feedback record."""

    timestamp_utc: str
    feedback_type: Literal["confirm", "false_positive", "false_negative"]
    ml_label: Literal["spam", "ham"]
    spam_probability: float = Field(..., ge=0.0, le=1.0)
    threshold: float = Field(..., ge=0.0, le=1.0)
    risk_tier: Literal["Safe", "Suspicious", "High Risk"]
    email_sha256: str
    excerpt: str


class NLPTokenContribution(BaseModel):
    """Single TF-IDF n-gram token contribution for an email."""

    token: str
    tfidf_weight: float
    contribution: float
    direction: Literal["spam", "ham"]


class NLPPredictionResult(BaseModel):
    """Structured TF-IDF NLP classifier prediction output."""

    label: Literal["spam", "ham"]
    is_spam: bool
    spam_probability: float = Field(..., ge=0.0, le=1.0)
    ham_probability: float = Field(..., ge=0.0, le=1.0)
    confidence: float = Field(..., ge=0.0, le=1.0)
    threshold: float = Field(0.5, ge=0.0, le=1.0)
    model_name: str
    top_tokens: list[NLPTokenContribution] = Field(default_factory=list)
