"""Human-in-the-loop feedback logging for false positive / missed spam tracking."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from src.preprocessing import PROJECT_ROOT
from src.schemas import FeedbackEntry

DEFAULT_FEEDBACK_LOG_PATH = PROJECT_ROOT / "data" / "feedback_log.jsonl"


def record_feedback(
    email_text: str,
    feedback_type: Literal["confirm", "false_positive", "false_negative"],
    ml_label: Literal["spam", "ham"],
    spam_probability: float,
    threshold: float,
    risk_tier: Literal["Safe", "Suspicious", "High Risk"],
    log_path: str | Path = DEFAULT_FEEDBACK_LOG_PATH,
) -> FeedbackEntry:
    """Append a validated human-in-the-loop feedback entry to JSONL storage."""
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    entry = FeedbackEntry(
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        feedback_type=feedback_type,
        ml_label=ml_label,
        spam_probability=round(float(spam_probability), 4),
        threshold=round(float(threshold), 4),
        risk_tier=risk_tier,
        email_sha256=hashlib.sha256(email_text.encode("utf-8", errors="replace")).hexdigest(),
        excerpt=" ".join(email_text.split())[:160],
    )
    with open(path, "a", encoding="utf-8") as f:
        f.write(entry.model_dump_json() + "\n")
    return entry


def load_feedback_stats(log_path: str | Path = DEFAULT_FEEDBACK_LOG_PATH) -> dict[str, int]:
    """Return aggregate counts of recorded human feedback."""
    path = Path(log_path)
    stats = {"total": 0, "confirm": 0, "false_positive": 0, "false_negative": 0}
    if not path.exists():
        return stats
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            ftype = item.get("feedback_type")
            if ftype in {"confirm", "false_positive", "false_negative"}:
                stats[ftype] += 1
                stats["total"] += 1
    return stats
