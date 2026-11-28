"""Preprocessing utilities for the UCI Spambase dataset."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.constants import ALL_COLUMNS, CAPITAL_RUN_COLS, FEATURE_COLUMNS, TARGET_COLUMN

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_RAW = PROJECT_ROOT / "data" / "spambase.data"
DEFAULT_DATA_CSV = PROJECT_ROOT / "data" / "spambase.csv"


def log1p_transform(x: np.ndarray | pd.DataFrame) -> np.ndarray:
    """Apply log(1 + x) element-wise; safe to pickle with joblib."""
    return np.log1p(np.asarray(x, dtype=np.float64))


def build_preprocessor(scale: bool = True) -> ColumnTransformer | object:
    """Build Spambase preprocessing transformer.

    Applies ``np.log1p`` to the 3 heavily skewed ``capital_run_length_*``
    columns while passing through the 54 percentage columns, followed optionally
    by ``StandardScaler``.
    """
    from sklearn.pipeline import Pipeline

    other_cols = [c for c in FEATURE_COLUMNS if c not in CAPITAL_RUN_COLS]
    col_tf = ColumnTransformer(
        transformers=[
            (
                "log_capital",
                FunctionTransformer(log1p_transform, validate=False, feature_names_out="one-to-one"),
                list(CAPITAL_RUN_COLS),
            ),
            ("passthrough_freq", "passthrough", other_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    if scale:
        return Pipeline(steps=[("log_transform", col_tf), ("scaler", StandardScaler())])
    return col_tf


def prepare_spambase_csv(
    raw_path: Path = DEFAULT_DATA_RAW,
    csv_path: Path = DEFAULT_DATA_CSV,
) -> pd.DataFrame:
    """Load raw headerless UCI ``spambase.data``, attach canonical headers, and save CSV."""
    if csv_path.exists():
        df = pd.read_csv(csv_path)
        if list(df.columns) == list(ALL_COLUMNS):
            return df

    if not raw_path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {raw_path}. Download UCI spambase.data first."
        )

    df = pd.read_csv(raw_path, header=None, names=list(ALL_COLUMNS))
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    return df


def load_clean_dataset(csv_path: Path = DEFAULT_DATA_CSV) -> tuple[pd.DataFrame, dict[str, int | float]]:
    """Load Spambase CSV, check nulls, drop duplicates, and return data + audit stats."""
    df_raw = prepare_spambase_csv(csv_path=csv_path)
    raw_rows = int(len(df_raw))
    null_count = int(df_raw.isna().sum().sum())
    dup_count = int(df_raw.duplicated().sum())

    raw_spam = int((df_raw[TARGET_COLUMN] == 1).sum())
    raw_ham = int((df_raw[TARGET_COLUMN] == 0).sum())

    df_clean = df_raw.drop_duplicates().reset_index(drop=True)
    clean_rows = int(len(df_clean))
    clean_spam = int((df_clean[TARGET_COLUMN] == 1).sum())
    clean_ham = int((df_clean[TARGET_COLUMN] == 0).sum())

    stats: dict[str, int | float] = {
        "raw_rows": raw_rows,
        "num_features": len(FEATURE_COLUMNS),
        "null_values": null_count,
        "duplicate_rows_dropped": dup_count,
        "clean_rows": clean_rows,
        "raw_spam_count": raw_spam,
        "raw_ham_count": raw_ham,
        "raw_spam_pct": round(100.0 * raw_spam / raw_rows, 2),
        "raw_ham_pct": round(100.0 * raw_ham / raw_rows, 2),
        "clean_spam_count": clean_spam,
        "clean_ham_count": clean_ham,
        "clean_spam_pct": round(100.0 * clean_spam / clean_rows, 2),
        "clean_ham_pct": round(100.0 * clean_ham / clean_rows, 2),
    }
    return df_clean, stats
