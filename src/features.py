"""Raw email text to 57 UCI Spambase feature extractor."""

from __future__ import annotations

import re
from collections import Counter

from src.constants import (
    CHAR_FREQ_SPECS,
    FEATURE_COLUMNS,
    WORD_FREQ_WORDS,
)
from src.schemas import EmailInput, SpambaseFeatures

_WORD_RE = re.compile(r"[a-zA-Z0-9]+")
_CAP_RUN_RE = re.compile(r"[A-Z]+")


def extract_features_dict(text: str) -> dict[str, float]:
    """Convert raw email text into the 57 canonical UCI Spambase features.

    Follows the exact formulas documented in ``spambase.names``:
    - ``word_freq_WORD``: ``100 * count(WORD) / total_words``, where a word is
      any contiguous alphanumeric sequence bounded by non-alphanumeric chars.
    - ``char_freq_CHAR``: ``100 * count(CHAR) / total_chars``.
    - ``capital_run_length_average``: mean length of contiguous uppercase runs.
    - ``capital_run_length_longest``: max length of contiguous uppercase runs.
    - ``capital_run_length_total``: sum of lengths of contiguous uppercase runs.
    """
    validated = EmailInput(text=text)
    raw = validated.text

    # 1. Word frequencies (case-insensitive alphanumeric tokens)
    tokens = _WORD_RE.findall(raw.lower())
    total_words = len(tokens)
    word_counts = Counter(tokens)

    features: dict[str, float] = {}
    for word in WORD_FREQ_WORDS:
        col = f"word_freq_{word}"
        features[col] = (100.0 * word_counts[word] / total_words) if total_words > 0 else 0.0

    # 2. Character frequencies (percentage of total characters)
    total_chars = len(raw)
    for char, col, _ in CHAR_FREQ_SPECS:
        features[col] = (100.0 * raw.count(char) / total_chars) if total_chars > 0 else 0.0

    # 3. Capital run-length features (uninterrupted sequences of A-Z)
    cap_runs = [len(match.group(0)) for match in _CAP_RUN_RE.finditer(raw)]
    if cap_runs:
        cap_total = float(sum(cap_runs))
        cap_longest = float(max(cap_runs))
        cap_average = cap_total / len(cap_runs)
    else:
        cap_total = 0.0
        cap_longest = 0.0
        cap_average = 0.0

    features["capital_run_length_average"] = cap_average
    features["capital_run_length_longest"] = cap_longest
    features["capital_run_length_total"] = cap_total

    # Guarantee exact canonical ordering
    return {col: round(float(features[col]), 6) for col in FEATURE_COLUMNS}


def extract_features(text: str) -> SpambaseFeatures:
    """Extract and validate 57 Spambase features as a Pydantic model."""
    return SpambaseFeatures.model_validate(extract_features_dict(text))


def extract_features_vector(text: str) -> list[float]:
    """Extract ordered 57-element feature vector from raw email text."""
    return extract_features(text).to_vector()
