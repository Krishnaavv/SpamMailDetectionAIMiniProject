"""TF-IDF NLP spam & phishing classifier trained on Enron-Spam + curated phishing corpora."""

from __future__ import annotations

import io
import json
import zipfile
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import requests
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.preprocessing import PROJECT_ROOT
from src.schemas import EmailInput, NLPPredictionResult, NLPTokenContribution

ENRON_SPAM_ZIP_URL = (
    "https://raw.githubusercontent.com/MWiechmann/enron_spam_data/master/enron_spam_data.zip"
)
CURATED_PHISHING_CSV_URL = (
    "https://raw.githubusercontent.com/sadat1971/Phishing_Email/main/Data/curated_set.csv"
)

MODERN_CORPUS_PATH = PROJECT_ROOT / "data" / "modern_email_corpus.csv.gz"
MODELS_DIR = PROJECT_ROOT / "models"
TFIDF_MODEL_PATH = MODELS_DIR / "tfidf_spam_model.joblib"
NLP_EVAL_RESULTS_PATH = MODELS_DIR / "nlp_evaluation_results.json"


def _subsample_curve(xs: np.ndarray, ys: np.ndarray, max_points: int = 180) -> tuple[list[float], list[float]]:
    if len(xs) <= max_points:
        return [round(float(x), 5) for x in xs], [round(float(y), 5) for y in ys]
    idx = np.linspace(0, len(xs) - 1, max_points, dtype=int)
    return [round(float(xs[i]), 5) for i in idx], [round(float(ys[i]), 5) for i in idx]


def download_and_prepare_corpus(
    output_path: Path = MODERN_CORPUS_PATH,
    force: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load or download Enron-Spam + curated university phishing datasets into a clean corpus."""
    if output_path.exists() and not force:
        df = pd.read_csv(output_path)
        df = df.dropna(subset=["text", "label"]).reset_index(drop=True)
        stats = {
            "clean_rows": int(len(df)),
            "spam_count": int((df["label"] == 1).sum()),
            "ham_count": int((df["label"] == 0).sum()),
            "sources": df["source"].value_counts().to_dict() if "source" in df.columns else {},
        }
        return df, stats

    # 1. Enron-Spam (Metsis et al.)
    r_enron = requests.get(ENRON_SPAM_ZIP_URL, timeout=90)
    r_enron.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r_enron.content)) as zf:
        csv_name = zf.namelist()[0]
        with zf.open(csv_name) as f:
            df_enron = pd.read_csv(f)

    subj = df_enron["Subject"].fillna("").astype(str).str.strip()
    body = df_enron["Message"].fillna("").astype(str).str.strip()
    enron_text = np.where(subj != "", "Subject: " + subj + "\n\n" + body, body)
    df_e = pd.DataFrame(
        {
            "text": enron_text,
            "label": (df_enron["Spam/Ham"].astype(str).str.lower().str.strip() == "spam").astype(int),
            "source": "enron_spam",
        }
    )

    # 2. Curated University Phishing (Stanford, Lehigh, UW + Enron ham)
    r_phish = requests.get(CURATED_PHISHING_CSV_URL, timeout=45)
    r_phish.raise_for_status()
    df_phish = pd.read_csv(io.StringIO(r_phish.text))
    df_p = pd.DataFrame(
        {
            "text": df_phish["text"].fillna("").astype(str).str.strip(),
            "label": df_phish["is_phishing"].astype(int),
            "source": "curated_phishing",
        }
    )

    df_raw = pd.concat([df_e, df_p], ignore_index=True)
    df_raw["text"] = df_raw["text"].astype(str).str.strip()
    df_raw = df_raw[df_raw["text"].str.len() > 0].reset_index(drop=True)
    raw_rows = int(len(df_raw))

    df_clean = df_raw.drop_duplicates(subset=["text"]).reset_index(drop=True)
    clean_rows = int(len(df_clean))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_clean.to_csv(output_path, index=False, compression="gzip")

    stats = {
        "raw_rows": raw_rows,
        "duplicate_rows_dropped": raw_rows - clean_rows,
        "clean_rows": clean_rows,
        "spam_count": int((df_clean["label"] == 1).sum()),
        "ham_count": int((df_clean["label"] == 0).sum()),
        "sources": df_clean["source"].value_counts().to_dict(),
    }
    return df_clean, stats


def _get_nlp_specs() -> list[dict[str, Any]]:
    return [
        {
            "name": "TF-IDF + Logistic Regression",
            "clf": LogisticRegression(C=3.0, max_iter=1000, random_state=42),
        },
        {
            "name": "TF-IDF + Calibrated LinearSVC",
            "clf": CalibratedClassifierCV(
                estimator=LinearSVC(C=1.0, random_state=42),
                cv=3,
            ),
        },
        {
            "name": "TF-IDF + Complement Naive Bayes",
            "clf": ComplementNB(alpha=0.2),
        },
    ]


def train_tfidf_models(
    corpus_path: Path = MODERN_CORPUS_PATH,
    models_dir: Path = MODELS_DIR,
) -> dict[str, Any]:
    """Train and benchmark TF-IDF NLP models on the deduplicated email text corpus."""
    models_dir.mkdir(parents=True, exist_ok=True)
    df_clean, dataset_stats = download_and_prepare_corpus(output_path=corpus_path)

    X = df_clean["text"].astype(str)
    y = df_clean["label"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    trained_pipelines: dict[str, Pipeline] = {}
    results: list[dict[str, Any]] = []

    for spec in _get_nlp_specs():
        name = spec["name"]
        print(f"Training NLP model: {name}...", flush=True)
        pipe = Pipeline(
            steps=[
                (
                    "tfidf",
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                        sublinear_tf=True,
                        max_features=30_000,
                        min_df=2,
                        stop_words="english",
                    ),
                ),
                ("clf", spec["clf"]),
            ]
        )
        cv_f1 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1", n_jobs=1)
        pipe.fit(X_train, y_train)
        trained_pipelines[name] = pipe

        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        pr_prec, pr_rec, _ = precision_recall_curve(y_test, y_prob)
        cm = confusion_matrix(y_test, y_pred)

        roc_fpr_s, roc_tpr_s = _subsample_curve(fpr, tpr)
        pr_rec_s, pr_prec_s = _subsample_curve(pr_rec, pr_prec)

        results.append(
            {
                "model": name,
                "cv_f1_mean": round(float(np.mean(cv_f1)), 4),
                "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
                "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
                "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
                "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
                "pr_auc": round(float(average_precision_score(y_test, y_prob)), 4),
                "confusion_matrix": cm.tolist(),
                "roc_fpr": roc_fpr_s,
                "roc_tpr": roc_tpr_s,
                "pr_recall": pr_rec_s,
                "pr_precision": pr_prec_s,
            }
        )

    results.sort(key=lambda r: (r["f1"], r["precision"], r["roc_auc"]), reverse=True)
    best_entry = results[0]
    best_name = best_entry["model"]
    best_pipe = trained_pipelines[best_name]

    bundle = {
        "model_name": best_name,
        "pipeline": best_pipe,
        "dataset_stats": {
            **dataset_stats,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
        },
        "test_metrics": {
            k: v
            for k, v in best_entry.items()
            if k not in {"roc_fpr", "roc_tpr", "pr_recall", "pr_precision"}
        },
    }
    joblib.dump(bundle, TFIDF_MODEL_PATH)

    payload = {
        "dataset_stats": bundle["dataset_stats"],
        "best_model": best_name,
        "models": results,
    }
    with open(NLP_EVAL_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    return payload


@lru_cache(maxsize=4)
def load_tfidf_bundle(model_path: str | Path = TFIDF_MODEL_PATH) -> dict[str, Any]:
    """Load the serialized TF-IDF NLP model bundle from disk."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"TF-IDF model artifact not found at {path}. Run `python -m src.nlp_model` first."
        )
    return joblib.load(path)


def _extract_linear_weights(clf: Any) -> np.ndarray | None:
    if hasattr(clf, "coef_"):
        return np.asarray(clf.coef_[0], dtype=np.float64)
    if hasattr(clf, "calibrated_classifiers_"):
        coefs = []
        for cal in clf.calibrated_classifiers_:
            est = getattr(cal, "estimator", None)
            if est is not None and hasattr(est, "coef_"):
                coefs.append(np.asarray(est.coef_[0], dtype=np.float64))
        if coefs:
            return np.mean(coefs, axis=0)
    if hasattr(clf, "feature_log_prob_"):
        probs = np.asarray(clf.feature_log_prob_, dtype=np.float64)
        if probs.shape[0] >= 2:
            # ComplementNB stores complement log probs (lower means more likely in class)
            if isinstance(clf, ComplementNB):
                return probs[0] - probs[1]
            return probs[1] - probs[0]
    return None


def predict_email_nlp(
    text: str,
    model_path: str | Path = TFIDF_MODEL_PATH,
    top_k: int = 8,
    threshold: float = 0.5,
) -> NLPPredictionResult:
    """Classify raw email text using the trained TF-IDF NLP pipeline."""
    if not (0.0 <= threshold <= 1.0):
        raise ValueError(f"Decision threshold must be in [0.0, 1.0], got {threshold}.")

    validated = EmailInput(text=text)
    bundle = load_tfidf_bundle(str(model_path))
    pipeline: Pipeline = bundle["pipeline"]
    model_name = str(bundle["model_name"])

    probs = pipeline.predict_proba([validated.text])[0]
    ham_prob = float(probs[0])
    spam_prob = float(probs[1])
    is_spam = spam_prob >= threshold
    label = "spam" if is_spam else "ham"
    confidence = spam_prob if is_spam else ham_prob

    # Per-email TF-IDF token contributions
    top_tokens: list[NLPTokenContribution] = []
    vec = pipeline.named_steps.get("tfidf")
    clf = pipeline.named_steps.get("clf")
    if vec is not None and clf is not None:
        x_sparse = vec.transform([validated.text])
        weights = _extract_linear_weights(clf)
        if weights is not None:
            feat_names = vec.get_feature_names_out()
            _, nonzero_cols = x_sparse.nonzero()
            scored: list[NLPTokenContribution] = []
            for idx in nonzero_cols:
                tfidf_w = float(x_sparse[0, idx])
                contrib = tfidf_w * float(weights[idx])
                scored.append(
                    NLPTokenContribution(
                        token=str(feat_names[idx]),
                        tfidf_weight=round(tfidf_w, 4),
                        contribution=round(contrib, 5),
                        direction="spam" if contrib >= 0 else "ham",
                    )
                )
            scored.sort(key=lambda item: abs(item.contribution), reverse=True)
            top_tokens = scored[:top_k]

    return NLPPredictionResult(
        label=label,
        is_spam=is_spam,
        spam_probability=round(spam_prob, 4),
        ham_probability=round(ham_prob, 4),
        confidence=round(confidence, 4),
        threshold=round(float(threshold), 4),
        model_name=model_name,
        top_tokens=top_tokens,
    )


if __name__ == "__main__":
    summary = train_tfidf_models()
    print(f"NLP Dataset stats: {summary['dataset_stats']}")
    print(f"Best NLP model: {summary['best_model']}")
    for m in summary["models"]:
        print(
            f"  {m['model']:32s} | Acc={m['accuracy']:.4f} | Prec={m['precision']:.4f} "
            f"| Rec={m['recall']:.4f} | F1={m['f1']:.4f} | AUC={m['roc_auc']:.4f} | PR-AUC={m['pr_auc']:.4f}"
        )
