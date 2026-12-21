"""Tests for .eml parsing, header mismatch detection, and URL defanging."""

from __future__ import annotations

from src.email_parser import defang_url, inspect_email_security, parse_raw_or_eml


def test_defang_url_replaces_scheme_and_dots():
    assert defang_url("https://secure-login.example.com/verify") == "hxxps://secure-login[.]example[.]com/verify"
    assert defang_url("http://192.168.1.10/auth") == "hxxp://192[.]168[.]1[.]10/auth"


def test_parse_eml_extracts_headers_attachments_and_flags():
    eml_payload = (
        "From: Billing Support <billing@trusted-bank.com>\r\n"
        "Reply-To: attacker@evil-domain.ru\r\n"
        "Subject: Urgent Invoice Verification\r\n"
        "MIME-Version: 1.0\r\n"
        "Content-Type: multipart/mixed; boundary=\"bnd123\"\r\n\r\n"
        "--bnd123\r\n"
        "Content-Type: text/plain; charset=\"utf-8\"\r\n\r\n"
        "Click https://bit.ly/claim-now or http://192.168.0.15/login to verify.\r\n"
        "--bnd123\r\n"
        "Content-Type: application/octet-stream\r\n"
        "Content-Disposition: attachment; filename=\"invoice_update.exe\"\r\n\r\n"
        "binary-placeholder\r\n"
        "--bnd123--\r\n"
    )
    extracted_text, signals = parse_raw_or_eml(eml_payload, filename="sample.eml")

    assert "Subject: Urgent Invoice Verification" in extracted_text
    assert signals.is_eml is True
    assert signals.from_reply_to_mismatch is True
    assert signals.has_attachments is True
    assert "invoice_update.exe" in signals.attachment_names
    assert signals.urls_found == 2
    assert len(signals.suspicious_urls) == 2
    assert any("Reply-To" in flag for flag in signals.risk_flags)
    assert any("invoice_update.exe" in flag for flag in signals.risk_flags)


def test_inspect_plain_text_without_eml_headers():
    signals = inspect_email_security("Hi George, see you at the HP Labs meeting tomorrow.")
    assert signals.is_eml is False
    assert signals.urls_found == 0
    assert signals.risk_flags == []
