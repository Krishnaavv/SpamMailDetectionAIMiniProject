"""Batch email scanning and exportable audit report generation."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Iterable

import pandas as pd

from src.email_parser import parse_raw_or_eml
from src.modern_signals import assess_modern_risk
from src.predict import predict_email
from src.schemas import BatchEmailItem, BatchEmailResult, BatchScanSummary
from src.train import BEST_MODEL_PATH


def scan_email_records(
    records: Iterable[BatchEmailItem | dict[str, str]],
    threshold: float = 0.5,
    model_path: str | Path = BEST_MODEL_PATH,
) -> BatchScanSummary:
    """Classify and risk-score a batch of raw or .eml emails."""
    validated_items = [
        item if isinstance(item, BatchEmailItem) else BatchEmailItem.model_validate(item)
        for item in records
    ]
    if not validated_items:
        return BatchScanSummary(
            total_scanned=0,
            spam_count=0,
            ham_count=0,
            high_risk_count=0,
            suspicious_count=0,
            safe_count=0,
            avg_spam_probability=0.0,
            threshold=threshold,
            results=[],
        )

    results: list[BatchEmailResult] = []
    prob_sum = 0.0
    spam_count = 0
    high_risk_count = 0
    suspicious_count = 0
    safe_count = 0

    for item in validated_items:
        parsed_text, sec_signals = parse_raw_or_eml(
            item.text,
            filename=item.id if item.id.lower().endswith(".eml") else None,
        )
        pred = predict_email(parsed_text, model_path=model_path, top_k=3, threshold=threshold)
        risk = assess_modern_risk(
            parsed_text,
            ml_spam_probability=pred.spam_probability,
            threshold=threshold,
            security_signals=sec_signals,
        )

        prob_sum += pred.spam_probability
        if pred.is_spam:
            spam_count += 1
        if risk.risk_tier == "High Risk":
            high_risk_count += 1
        elif risk.risk_tier == "Suspicious":
            suspicious_count += 1
        else:
            safe_count += 1

        top_sig = (
            pred.top_contributing_features[0].display_name
            if pred.top_contributing_features
            else ""
        )
        clean_excerpt = " ".join(parsed_text.split())[:120]

        results.append(
            BatchEmailResult(
                id=item.id,
                ml_label=pred.label,
                spam_probability=pred.spam_probability,
                modern_risk_score=risk.modern_risk_score,
                combined_risk_score=risk.combined_risk_score,
                risk_tier=risk.risk_tier,
                urls_found=sec_signals.urls_found,
                risk_flags_count=len(sec_signals.risk_flags),
                top_signal=top_sig,
                excerpt=clean_excerpt,
            )
        )

    total = len(results)
    return BatchScanSummary(
        total_scanned=total,
        spam_count=spam_count,
        ham_count=total - spam_count,
        high_risk_count=high_risk_count,
        suspicious_count=suspicious_count,
        safe_count=safe_count,
        avg_spam_probability=round(prob_sum / total, 4),
        threshold=round(float(threshold), 4),
        results=results,
    )


def batch_summary_to_dataframe(summary: BatchScanSummary) -> pd.DataFrame:
    """Convert a BatchScanSummary into a tabular DataFrame."""
    return pd.DataFrame([r.model_dump() for r in summary.results])


def batch_summary_to_csv(summary: BatchScanSummary) -> str:
    """Serialize batch scan results to CSV text."""
    df = batch_summary_to_dataframe(summary)
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue()


def batch_summary_to_json(summary: BatchScanSummary) -> str:
    """Serialize full batch scan summary and results to formatted JSON."""
    return summary.model_dump_json(indent=2)
