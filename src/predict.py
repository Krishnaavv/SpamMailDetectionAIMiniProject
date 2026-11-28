"""Model loading, prediction, and per-email feature contribution analysis."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.constants import FEATURE_COLUMNS, FEATURE_DISPLAY_NAMES
from src.features import extract_features
from src.schemas import FeatureContribution, PredictionResult, SpambaseFeatures
from src.train import BEST_MODEL_PATH


@lru_cache(maxsize=4)
def load_model_bundle(model_path: str | Path = BEST_MODEL_PATH) -> dict[str, Any]:
    """Load the serialized joblib model bundle from disk."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model artifact not found at {path}. Run `python -m src.train` first."
        )
    return joblib.load(path)


def compute_top_contributions(
    feature_dict: dict[str, float],
    bundle: dict[str, Any],
    top_k: int = 8,
) -> list[FeatureContribution]:
    """Rank features by local signed contribution toward spam (+) or ham (-)."""
    rf_importances: dict[str, float] = bundle.get("rf_importances", {})
    ham_means: dict[str, float] = bundle.get("ham_means", {})
    spam_means: dict[str, float] = bundle.get("spam_means", {})
    feature_stds: dict[str, float] = bundle.get("feature_stds", {})

    scored: list[FeatureContribution] = []
    for col in FEATURE_COLUMNS:
        val = float(feature_dict.get(col, 0.0))
        ham_m = float(ham_means.get(col, 0.0))
        spam_m = float(spam_means.get(col, 0.0))
        std = max(float(feature_stds.get(col, 1.0)), 1e-6)
        imp = float(rf_importances.get(col, 0.01))

        midpoint = 0.5 * (ham_m + spam_m)
        class_direction = 1.0 if spam_m >= ham_m else -1.0
        # Weight standardized deviation from class midpoint by RF importance
        raw_score = imp * ((val - midpoint) / std) * class_direction

        # Boost visibility for signals actually observed in the email text
        if val == 0.0:
            raw_score *= 0.25

        scored.append(
            FeatureContribution(
                feature=col,
                display_name=FEATURE_DISPLAY_NAMES.get(col, col),
                value=round(val, 4),
                contribution=round(float(raw_score), 5),
                direction="spam" if raw_score >= 0 else "ham",
            )
        )

    scored.sort(key=lambda item: abs(item.contribution), reverse=True)
    return scored[:top_k]


def predict_from_features(
    features: SpambaseFeatures | dict[str, float],
    model_path: str | Path = BEST_MODEL_PATH,
    top_k: int = 8,
) -> PredictionResult:
    """Validate 57 Spambase features and run the trained ML pipeline."""
    validated = (
        features
        if isinstance(features, SpambaseFeatures)
        else SpambaseFeatures.model_validate(features)
    )
    feature_dict = validated.to_feature_dict()
    bundle = load_model_bundle(str(model_path))

    pipeline = bundle["pipeline"]
    model_name = str(bundle["model_name"])
    df_row = pd.DataFrame([feature_dict], columns=list(FEATURE_COLUMNS))

    probs = pipeline.predict_proba(df_row)[0]
    ham_prob = float(probs[0])
    spam_prob = float(probs[1])
    is_spam = spam_prob >= 0.5
    label = "spam" if is_spam else "ham"
    confidence = spam_prob if is_spam else ham_prob

    contributions = compute_top_contributions(feature_dict, bundle, top_k=top_k)

    return PredictionResult(
        label=label,
        is_spam=is_spam,
        spam_probability=round(spam_prob, 4),
        ham_probability=round(ham_prob, 4),
        confidence=round(confidence, 4),
        model_name=model_name,
        top_contributing_features=contributions,
        features=feature_dict,
    )


def predict_email(
    text: str,
    model_path: str | Path = BEST_MODEL_PATH,
    top_k: int = 8,
) -> PredictionResult:
    """Extract 57 Spambase features from raw email text and return prediction."""
    spambase_features = extract_features(text)
    return predict_from_features(spambase_features, model_path=model_path, top_k=top_k)
