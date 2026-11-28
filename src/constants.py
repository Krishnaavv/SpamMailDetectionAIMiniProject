"""Canonical UCI Spambase feature definitions and dataset constants."""

from __future__ import annotations

WORD_FREQ_WORDS: tuple[str, ...] = (
    "make",
    "address",
    "all",
    "3d",
    "our",
    "over",
    "remove",
    "internet",
    "order",
    "mail",
    "receive",
    "will",
    "people",
    "report",
    "addresses",
    "free",
    "business",
    "email",
    "you",
    "credit",
    "your",
    "font",
    "000",
    "money",
    "hp",
    "hpl",
    "george",
    "650",
    "lab",
    "labs",
    "telnet",
    "857",
    "data",
    "415",
    "85",
    "technology",
    "1999",
    "parts",
    "pm",
    "direct",
    "cs",
    "meeting",
    "original",
    "project",
    "re",
    "edu",
    "table",
    "conference",
)

WORD_FREQ_COLS: tuple[str, ...] = tuple(f"word_freq_{w}" for w in WORD_FREQ_WORDS)

CHAR_FREQ_SPECS: tuple[tuple[str, str, str], ...] = (
    (";", "char_freq_;", "char_freq_semicolon"),
    ("(", "char_freq_(", "char_freq_lparen"),
    ("[", "char_freq_[", "char_freq_lbracket"),
    ("!", "char_freq_!", "char_freq_exclamation"),
    ("$", "char_freq_$", "char_freq_dollar"),
    ("#", "char_freq_#", "char_freq_hash"),
)

CHAR_FREQ_COLS: tuple[str, ...] = tuple(col for _, col, _ in CHAR_FREQ_SPECS)

CAPITAL_RUN_COLS: tuple[str, ...] = (
    "capital_run_length_average",
    "capital_run_length_longest",
    "capital_run_length_total",
)

FEATURE_COLUMNS: tuple[str, ...] = WORD_FREQ_COLS + CHAR_FREQ_COLS + CAPITAL_RUN_COLS
TARGET_COLUMN: str = "spam"
ALL_COLUMNS: tuple[str, ...] = FEATURE_COLUMNS + (TARGET_COLUMN,)

assert len(FEATURE_COLUMNS) == 57, f"Expected 57 features, got {len(FEATURE_COLUMNS)}"

FEATURE_DISPLAY_NAMES: dict[str, str] = {
    **{f"word_freq_{w}": f"Word '{w}' (%)" for w in WORD_FREQ_WORDS},
    "char_freq_;": "Character ';' (%)",
    "char_freq_(": "Character '(' (%)",
    "char_freq_[": "Character '[' (%)",
    "char_freq_!": "Character '!' (%)",
    "char_freq_$": "Character '$' (%)",
    "char_freq_#": "Character '#' (%)",
    "capital_run_length_average": "Avg. Capital Run Length",
    "capital_run_length_longest": "Longest Capital Run Length",
    "capital_run_length_total": "Total Capital Letters",
}
