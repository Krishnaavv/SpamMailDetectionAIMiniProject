"""Tests for modern phishing risk scoring, inline highlighting, batch scan, and feedback."""

from __future__ import annotations

import json

from src.batch import batch_summary_to_csv, batch_summary_to_json, scan_email_records
from src.email_parser import inspect_email_security
from src.feedback import load_feedback_stats, record_feedback
from src.modern_signals import assess_modern_risk, render_highlighted_email_html


def test_modern_risk_detects_credential_phishing_and_spoofing():
    phish = (
        "Security alert: unusual sign-in detected. Verify your account within 24 hours "
        "to avoid suspension at https://bit.ly/verify-mfa"
    )
    signals = inspect_email_security(phish)
    risk = assess_modern_risk(
        phish,
        ml_spam_probability=0.25,
        threshold=0.5,
        security_signals=signals,
    )
    assert risk.modern_risk_score >= 0.5
    assert risk.risk_tier in {"Suspicious", "High Risk"}
    assert "Credential / Account Phishing" in risk.matched_categories
    assert "Suspicious Links" in risk.matched_categories


def test_highlighted_html_escapes_script_tags():
    raw = "<script>alert(1)</script> Urgent: verify your account immediately!"
    rendered = render_highlighted_email_html(raw, matched_phrases=["verify your account", "urgent"])
    assert "<script>" not in rendered
    assert "&lt;script&gt;" in rendered
    assert "<mark" in rendered


def test_batch_scan_and_exports():
    records = [
        {"id": "spam-1", "text": "FREE CASH $5000!! Click here to claim your prize NOW!!"},
        {"id": "ham-1", "text": "Hi George, please review the HP Labs 1999 project report."},
    ]
    summary = scan_email_records(records, threshold=0.5)
    assert summary.total_scanned == 2
    assert summary.spam_count >= 1
    assert len(summary.results) == 2

    csv_text = batch_summary_to_csv(summary)
    assert "spam-1" in csv_text
    assert "ham-1" in csv_text

    parsed_json = json.loads(batch_summary_to_json(summary))
    assert parsed_json["total_scanned"] == 2


def test_feedback_logging_and_stats(tmp_path):
    log_file = tmp_path / "feedback.jsonl"
    record_feedback("Test spam", "confirm", "spam", 0.91, 0.5, "High Risk", log_path=log_file)
    record_feedback("Test ham", "false_positive", "spam", 0.62, 0.5, "Suspicious", log_path=log_file)

    stats = load_feedback_stats(log_path=log_file)
    assert stats == {"total": 2, "confirm": 1, "false_positive": 1, "false_negative": 0}
