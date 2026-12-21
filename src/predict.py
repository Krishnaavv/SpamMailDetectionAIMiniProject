"""Model loading, prediction, and per-email feature contribution analysis."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from src.constants import CAPITAL_RUN_COLS, FEATURE_COLUMNS, FEATURE_DISPLAY_NAMES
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


def _transformed_column_names(preprocessor: Any) -> list[str]:
    """Return transformed column names matching ``build_preprocessor`` output order."""
    if preprocessor is not None and hasattr(preprocessor, "get_feature_names_out"):
        try:
            return [str(c) for c in preprocessor.get_feature_names_out()]
        except Exception:
            pass
    other_cols = [c for c in FEATURE_COLUMNS if c not in CAPITAL_RUN_COLS]
    return list(CAPITAL_RUN_COLS) + other_cols


def _tree_spam_prob(tree: Any, node_id: int) -> float:
    """Compute binary spam class probability at a decision tree node."""
    counts = tree.value[node_id][0]
    total = float(np.sum(counts))
    if total <= 0.0:
        return 0.0
    return float(counts[1] / total)


def _compute_tree_path_contributions(
    clf: RandomForestClassifier | DecisionTreeClassifier,
    x_transformed: np.ndarray,
) -> np.ndarray:
    """Compute exact Saabas tree-path local contributions toward spam probability."""
    estimators = clf.estimators_ if isinstance(clf, RandomForestClassifier) else [clf]
    x_vec = x_transformed[0]
    n_features = len(x_vec)
    total_contribs = np.zeros(n_features, dtype=np.float64)

    for est in estimators:
        tree = est.tree_
        node = 0
        while tree.children_left[node] != tree.children_right[node]:
            feat_idx = int(tree.feature[node])
            thresh = float(tree.threshold[node])
            next_node = (
                int(tree.children_left[node])
                if x_vec[feat_idx] <= thresh
                else int(tree.children_right[node])
            )
            p_parent = _tree_spam_prob(tree, node)
            p_child = _tree_spam_prob(tree, next_node)
            total_contribs[feat_idx] += p_child - p_parent
            node = next_node

    return total_contribs / max(len(estimators), 1)


def compute_top_contributions(
    feature_dict: dict[str, float],
    bundle: dict[str, Any],
    top_k: int = 8,
) -> list[FeatureContribution]:
    """Rank features by local signed contribution toward spam (+) or ham (-).

    Uses exact Saabas tree-path probability decomposition for Random Forest /
    Decision Tree pipelines, standardized linear contributions for Logistic
    Regression, and falls back to importance-weighted deviation otherwise.
    """
    pipeline = bundle.get("pipeline")
    if pipeline is not None and hasattr(pipeline, "named_steps"):
        preprocess = pipeline.named_steps.get("preprocess")
        clf = pipeline.named_steps.get("clf")
        if preprocess is not None and clf is not None:
            df_row = pd.DataFrame([feature_dict], columns=list(FEATURE_COLUMNS))
            x_transformed = np.asarray(preprocess.transform(df_row), dtype=np.float64)
            col_names = _transformed_column_names(preprocess)

            raw_contribs: np.ndarray | None = None
            if isinstance(clf, (RandomForestClassifier, DecisionTreeClassifier)):
                raw_contribs = _compute_tree_path_contributions(clf, x_transformed)
            elif isinstance(clf, LogisticRegression):
                raw_contribs = x_transformed[0] * clf.coef_[0]

            if raw_contribs is not None and len(raw_contribs) == len(col_names):
                scored: list[FeatureContribution] = []
                for col, contrib in zip(col_names, raw_contribs):
                    val = float(feature_dict.get(col, 0.0))
                    score = float(contrib)
                    scored.append(
                        FeatureContribution(
                            feature=col,
                            display_name=FEATURE_DISPLAY_NAMES.get(col, col),
                            value=round(val, 4),
                            contribution=round(score, 5),
                            direction="spam" if score >= 0 else "ham",
                        )
                    )
                scored.sort(key=lambda item: abs(item.contribution), reverse=True)
                return scored[:top_k]

    # Heuristic fallback for non-tree / non-linear models or partial bundles
    rf_importances: dict[str, float] = bundle.get("rf_importances", {})
    ham_means: dict[str, float] = bundle.get("ham_means", {})
    spam_means: dict[str, float] = bundle.get("spam_means", {})
    feature_stds: dict[str, float] = bundle.get("feature_stds", {})

    scored = []
    for col in FEATURE_COLUMNS:
        val = float(feature_dict.get(col, 0.0))
        ham_m = float(ham_means.get(col, 0.0))
        spam_m = float(spam_means.get(col, 0.0))
        std = max(float(feature_stds.get(col, 1.0)), 1e-6)
        imp = float(rf_importances.get(col, 0.01))

        midpoint = 0.5 * (ham_m + spam_m)
        class_direction = 1.0 if spam_m >= ham_m else -1.0
        raw_score = imp * ((val - midpoint) / std) * class_direction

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
    threshold: float = 0.5,
) -> PredictionResult:
    """Validate 57 Spambase features and run the trained ML pipeline."""
    if not (0.0 <= threshold <= 1.0):
        raise ValueError(f"Decision threshold must be in [0.0, 1.0], got {threshold}.")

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
    is_spam = spam_prob >= threshold
    label = "spam" if is_spam else "ham"
    confidence = spam_prob if is_spam else ham_prob

    contributions = compute_top_contributions(feature_dict, bundle, top_k=top_k)

    return PredictionResult(
        label=label,
        is_spam=is_spam,
        spam_probability=round(spam_prob, 4),
        ham_probability=round(ham_prob, 4),
        confidence=round(confidence, 4),
        threshold=round(float(threshold), 4),
        model_name=model_name,
        top_contributing_features=contributions,
        features=feature_dict,
    )


def predict_email(
    text: str,
    model_path: str | Path = BEST_MODEL_PATH,
    top_k: int = 8,
    threshold: float = 0.5,
) -> PredictionResult:
    """Extract 57 Spambase features from raw email text and return prediction."""
    spambase_features = extract_features(text)
    return predict_from_features(
        spambase_features,
        model_path=model_path,
        top_k=top_k,
        threshold=threshold,
    )
