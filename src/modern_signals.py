"""Modern phishing/scam signal scoring and safe inline cue highlighting."""

from __future__ import annotations

import html
import re
from typing import Iterable

from src.schemas import EmailSecuritySignals, ModernRiskAssessment

_CATEGORY_PATTERNS: tuple[tuple[str, float, tuple[str, ...]], ...] = (
    (
        "Credential / Account Phishing",
        0.28,
        (
            "verify your account",
            "confirm your identity",
            "unusual sign-in",
            "password expired",
            "reset your password",
            "account suspended",
            "account locked",
            "security alert",
            "mfa",
            "2fa",
            "authenticate",
            "login attempt",
        ),
    ),
    (
        "Urgency / Coercion",
        0.20,
        (
            "within 24 hours",
            "within 48 hours",
            "final notice",
            "action required",
            "urgent",
            "immediately",
            "suspend",
            "avoid termination",
        ),
    ),
    (
        "Financial / Crypto / Gift Card Lure",
        0.26,
        (
            "wire transfer",
            "gift card",
            "bitcoin",
            "crypto",
            "seed phrase",
            "wallet",
            "tax refund",
            "claim your",
            "cash prize",
            "invoice attached",
            "bank details",
        ),
    ),
    (
        "Deceptive Call-to-Action",
        0.16,
        (
            "click here",
            "click below",
            "verify now",
            "update payment",
            "claim now",
            "reply remove",
        ),
    ),
)

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\ufeff]")


def assess_modern_risk(
    email_text: str,
    ml_spam_probability: float,
    threshold: float = 0.5,
    security_signals: EmailSecuritySignals | None = None,
) -> ModernRiskAssessment:
    """Assess modern phishing/scam risk and combine it with the ML probability."""
    lower = email_text.lower()
    matched_categories: list[str] = []
    matched_phrases: list[str] = []
    raw_score = 0.0

    for category, weight, phrases in _CATEGORY_PATTERNS:
        hits = [p for p in phrases if p in lower]
        if hits:
            matched_categories.append(category)
            # Additional hits in same category add smaller incremental weight
            raw_score += weight + min(0.10, 0.04 * (len(hits) - 1))
            for h in hits:
                if h not in matched_phrases:
                    matched_phrases.append(h)

    obfuscation_detected = bool(_ZERO_WIDTH_RE.search(email_text))
    if obfuscation_detected:
        raw_score += 0.22
        matched_categories.append("Unicode Obfuscation")

    if security_signals is not None:
        if security_signals.from_reply_to_mismatch:
            raw_score += 0.30
            if "Header Spoofing" not in matched_categories:
                matched_categories.append("Header Spoofing")
        if security_signals.suspicious_urls:
            raw_score += min(0.35, 0.20 + 0.08 * (len(security_signals.suspicious_urls) - 1))
            if "Suspicious Links" not in matched_categories:
                matched_categories.append("Suspicious Links")
        if security_signals.risk_flags and not security_signals.suspicious_urls and not security_signals.from_reply_to_mismatch:
            raw_score += min(0.20, 0.10 * len(security_signals.risk_flags))

    modern_score = round(min(1.0, max(0.0, raw_score)), 4)
    blended = 0.55 * float(ml_spam_probability) + 0.45 * modern_score
    combined_score = round(min(1.0, max(float(ml_spam_probability), blended)), 4)

    if (ml_spam_probability >= threshold and combined_score >= 0.65) or combined_score >= 0.72:
        risk_tier = "High Risk"
    elif ml_spam_probability >= threshold or combined_score >= 0.40:
        risk_tier = "Suspicious"
    else:
        risk_tier = "Safe"

    return ModernRiskAssessment(
        modern_risk_score=modern_score,
        combined_risk_score=combined_score,
        risk_tier=risk_tier,
        matched_categories=matched_categories,
        matched_phrases=matched_phrases,
        obfuscation_detected=obfuscation_detected,
    )


def render_highlighted_email_html(
    email_text: str,
    matched_phrases: Iterable[str],
    extra_keywords: Iterable[str] = (),
) -> str:
    """Safely HTML-escape email text and highlight matched phishing/spam phrases."""
    escaped = html.escape(email_text)
    terms = sorted(
        {t.strip() for t in [*matched_phrases, *extra_keywords] if len(t.strip()) >= 2},
        key=len,
        reverse=True,
    )
    if terms:
        pattern = re.compile(
            "(" + "|".join(re.escape(html.escape(t)) for t in terms) + ")",
            flags=re.IGNORECASE,
        )
        escaped = pattern.sub(
            r'<mark style="background-color:#F2E3B6;color:#1B1B18;padding:1px 3px;border-radius:3px;">\1</mark>',
            escaped,
        )
    escaped = escaped.replace("\n", "<br>")
    return (
        '<div style="font-family:Consolas,monospace;font-size:0.88rem;line-height:1.55;'
        'background-color:#FAF9F6;color:#1B1B18;padding:12px;border:1px solid #DEDAD0;'
        'border-radius:6px;white-space:normal;">'
        f"{escaped}</div>"
    )
