"""Email (.eml / raw text) parsing and header/URL security signal extraction."""

from __future__ import annotations

import email
import html
import re
from email import policy
from email.message import EmailMessage
from email.utils import parseaddr
from urllib.parse import urlparse

from src.schemas import EmailSecuritySignals

_URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>\"'()]+", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<(?:html|body|div|table|a|p|br|span)\b[^>]*>", re.IGNORECASE)
_ALL_TAGS_RE = re.compile(r"<[^>]+>")
_IPV4_RE = re.compile(r"^\d{1,3}(?:\.\d{1,3}){3}$")
_RFC_HEADER_RE = re.compile(
    r"^(?:From|To|Subject|Date|MIME-Version|Content-Type|Return-Path|Reply-To):\s+",
    re.IGNORECASE | re.MULTILINE,
)

_URL_SHORTENERS = frozenset(
    {
        "bit.ly",
        "tinyurl.com",
        "t.co",
        "goo.gl",
        "ow.ly",
        "is.gd",
        "cutt.ly",
        "rb.gy",
        "shorturl.at",
    }
)


def defang_url(url: str) -> str:
    """Defang a URL so it cannot be accidentally clicked in UI or reports."""
    cleaned = url.strip().rstrip(".,;!?")
    lower = cleaned.lower()
    if lower.startswith("https://"):
        prefix = "hxxps://"
        rest = cleaned[8:]
    elif lower.startswith("http://"):
        prefix = "hxxp://"
        rest = cleaned[7:]
    else:
        prefix = ""
        rest = cleaned

    if "/" in rest:
        host, path = rest.split("/", 1)
        return f"{prefix}{host.replace('.', '[.]')}/{path}"
    return f"{prefix}{rest.replace('.', '[.]')}"


def _is_suspicious_url(url: str) -> tuple[bool, str | None]:
    """Check a URL for common phishing/obfuscation heuristics."""
    normalized = url if url.lower().startswith(("http://", "https://")) else f"http://{url}"
    parsed = urlparse(normalized)
    host = (parsed.hostname or "").lower()
    netloc = parsed.netloc.lower()

    if "@" in netloc:
        return True, "credential-style '@' obfuscation in URL"
    if _IPV4_RE.match(host):
        return True, "raw IP address host in URL"
    if "xn--" in host:
        return True, "punycode / internationalized domain in URL"
    if host in _URL_SHORTENERS:
        return True, f"URL shortener ({host})"
    if host.count(".") >= 4:
        return True, "deeply nested subdomain in URL"
    return False, None


def _strip_html(raw_html: str) -> str:
    """Convert HTML email fragment into readable plain text."""
    text = re.sub(r"<(script|style)\b[^>]*>.*?</\1>", " ", raw_html, flags=re.IGNORECASE | re.DOTALL)
    text = _ALL_TAGS_RE.sub(" ", text)
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def _looks_like_eml(text: str, filename: str | None = None) -> bool:
    if filename and filename.lower().endswith(".eml"):
        return True
    head = text[:2000]
    header_hits = _RFC_HEADER_RE.findall(head)
    # Require >=2 RFC headers (e.g. From + Subject, or Content-Type + MIME-Version)
    return len(header_hits) >= 2


def parse_raw_or_eml(
    raw_content: str | bytes,
    filename: str | None = None,
) -> tuple[str, EmailSecuritySignals]:
    """Parse raw pasted text or an ``.eml`` payload into clean ML text and security signals."""
    if isinstance(raw_content, bytes):
        raw_text_probe = raw_content.decode("utf-8", errors="replace")
        is_eml = _looks_like_eml(raw_text_probe, filename=filename)
        msg: EmailMessage | None = (
            email.message_from_bytes(raw_content, policy=policy.default) if is_eml else None
        )
    else:
        raw_text_probe = raw_content
        is_eml = _looks_like_eml(raw_text_probe, filename=filename)
        msg = email.message_from_string(raw_content, policy=policy.default) if is_eml else None

    subject: str | None = None
    sender: str | None = None
    reply_to: str | None = None
    has_html = False
    attachment_names: list[str] = []
    plain_parts: list[str] = []
    html_parts: list[str] = []

    if msg is not None:
        subject = str(msg.get("Subject", "")).strip() or None
        sender = str(msg.get("From", "")).strip() or None
        reply_to = str(msg.get("Reply-To", "")).strip() or None

        if msg.is_multipart():
            for part in msg.walk():
                ctype = part.get_content_type()
                disp = str(part.get_content_disposition() or "").lower()
                fname = part.get_filename()
                if fname:
                    attachment_names.append(str(fname))
                if disp == "attachment":
                    continue
                try:
                    payload = part.get_content()
                except Exception:
                    raw_bytes = part.get_payload(decode=True) or b""
                    payload = raw_bytes.decode("utf-8", errors="replace")
                if not isinstance(payload, str):
                    continue
                if ctype == "text/plain":
                    plain_parts.append(payload)
                elif ctype == "text/html":
                    has_html = True
                    html_parts.append(payload)
        else:
            ctype = msg.get_content_type()
            try:
                payload = msg.get_content()
            except Exception:
                raw_bytes = msg.get_payload(decode=True) or b""
                payload = raw_bytes.decode("utf-8", errors="replace")
            if isinstance(payload, str):
                if ctype == "text/html":
                    has_html = True
                    html_parts.append(payload)
                else:
                    plain_parts.append(payload)

        body_text = "\n\n".join(p.strip() for p in plain_parts if p.strip())
        if not body_text and html_parts:
            body_text = "\n\n".join(_strip_html(h) for h in html_parts if h.strip())

        combined_text = f"Subject: {subject}\n\n{body_text}".strip() if subject else body_text.strip()
        if not combined_text:
            combined_text = raw_text_probe.strip()
        url_scan_corpus = "\n".join([combined_text, *html_parts])
    else:
        combined_text = raw_text_probe.strip()
        has_html = bool(_HTML_TAG_RE.search(combined_text))
        if has_html:
            url_scan_corpus = combined_text
            combined_text = _strip_html(combined_text) or combined_text
        else:
            url_scan_corpus = combined_text

    # Header mismatch check
    from_addr = parseaddr(sender or "")[1].lower()
    reply_addr = parseaddr(reply_to or "")[1].lower()
    from_reply_mismatch = bool(from_addr and reply_addr and from_addr != reply_addr)

    # URL extraction + defanging + suspicious checks
    seen_urls: list[str] = []
    for match in _URL_RE.findall(url_scan_corpus):
        cleaned = match.rstrip(".,;!?\"'>)")
        if cleaned not in seen_urls:
            seen_urls.append(cleaned)

    defanged_urls = [defang_url(u) for u in seen_urls]
    suspicious_urls: list[str] = []
    risk_flags: list[str] = []

    if from_reply_mismatch:
        risk_flags.append(f"From ({from_addr}) differs from Reply-To ({reply_addr})")

    for raw_u, defanged_u in zip(seen_urls, defanged_urls):
        is_susp, reason = _is_suspicious_url(raw_u)
        if is_susp and reason:
            suspicious_urls.append(defanged_u)
            risk_flags.append(f"Suspicious link ({reason}): {defanged_u}")

    if attachment_names:
        risky_exts = (".exe", ".scr", ".js", ".vbs", ".bat", ".cmd", ".zip", ".html", ".htm")
        for fname in attachment_names:
            if fname.lower().endswith(risky_exts):
                risk_flags.append(f"Potentially risky attachment: {fname}")

    if has_html and not plain_parts and is_eml:
        risk_flags.append("HTML-only email body (no text/plain part)")

    signals = EmailSecuritySignals(
        is_eml=is_eml,
        subject=subject,
        sender=sender,
        reply_to=reply_to,
        from_reply_to_mismatch=from_reply_mismatch,
        has_html=has_html,
        has_attachments=bool(attachment_names),
        attachment_names=attachment_names,
        urls_found=len(seen_urls),
        defanged_urls=defanged_urls[:20],
        suspicious_urls=suspicious_urls[:20],
        risk_flags=risk_flags,
    )
    return combined_text, signals


def inspect_email_security(email_text: str) -> EmailSecuritySignals:
    """Extract header, attachment, and URL security signals from raw email text."""
    _, signals = parse_raw_or_eml(email_text)
    return signals
