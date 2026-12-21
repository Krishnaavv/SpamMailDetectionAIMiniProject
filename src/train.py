"""Training, 5-fold CV hyperparameter tuning, evaluation, and artifact export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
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
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.constants import CAPITAL_RUN_COLS, FEATURE_COLUMNS, TARGET_COLUMN
from src.preprocessing import DEFAULT_DATA_CSV, PROJECT_ROOT, build_preprocessor, load_clean_dataset

MODELS_DIR = PROJECT_ROOT / "models"
BEST_MODEL_PATH = MODELS_DIR / "best_spam_model.joblib"
EVAL_RESULTS_PATH = MODELS_DIR / "evaluation_results.json"
FIGURES_DIR = PROJECT_ROOT / "paper" / "figures"


def get_model_specs() -> list[dict[str, Any]]:
    """Return the 7 classical ML model families and GridSearchCV parameter grids."""
    return [
        {
            "name": "Logistic Regression",
            "scale": True,
            "estimator": LogisticRegression(max_iter=2000, random_state=42),
            "param_grid": {
                "clf__C": [0.01, 0.1, 1.0, 10.0],
            },
        },
        {
            "name": "Decision Tree",
            "scale": False,
            "estimator": DecisionTreeClassifier(random_state=42),
            "param_grid": {
                "clf__max_depth": [5, 10, 15, None],
                "clf__min_samples_split": [2, 5, 10],
            },
        },
        {
            "name": "Gaussian Naive Bayes",
            "scale": True,
            "estimator": GaussianNB(),
            "param_grid": {
                "clf__var_smoothing": [1e-9, 1e-7, 1e-5],
            },
        },
        {
            "name": "Multinomial Naive Bayes",
            "scale": False,
            "estimator": MultinomialNB(),
            "param_grid": {
                "clf__alpha": [0.1, 0.5, 1.0, 2.0],
            },
        },
        {
            "name": "K-Nearest Neighbors",
            "scale": True,
            "estimator": KNeighborsClassifier(),
            "param_grid": {
                "clf__n_neighbors": [3, 5, 7, 11],
                "clf__weights": ["uniform", "distance"],
            },
        },
        {
            "name": "Random Forest",
            "scale": False,
            "estimator": RandomForestClassifier(random_state=42, n_jobs=1),
            "param_grid": {
                "clf__n_estimators": [100, 200],
                "clf__max_depth": [None, 15, 25],
                "clf__min_samples_split": [2, 5],
            },
        },
        {
            "name": "Gradient Boosting",
            "scale": False,
            "estimator": GradientBoostingClassifier(random_state=42),
            "param_grid": {
                "clf__n_estimators": [100, 200],
                "clf__learning_rate": [0.05, 0.1],
                "clf__max_depth": [3, 5],
            },
        },
    ]


def _transformed_feature_names(preprocessor: Any) -> list[str]:
    """Return output column order produced by ``build_preprocessor``."""
    other_cols = [c for c in FEATURE_COLUMNS if c not in CAPITAL_RUN_COLS]
    return list(CAPITAL_RUN_COLS) + other_cols


def _generate_paper_figures(
    df_clean: pd.DataFrame,
    results: list[dict[str, Any]],
    rf_importances: dict[str, float],
    lr_coefs: dict[str, float],
    figures_dir: Path = FIGURES_DIR,
) -> None:
    """Save publication-ready PNG figures for the IEEE conference paper."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", font_scale=1.0)

    # 1. Class distribution + Top separating features
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    counts = df_clean[TARGET_COLUMN].value_counts().sort_index()
    axes[0].bar(["Ham (0)", "Spam (1)"], [counts[0], counts[1]], color=["#2E86AB", "#D64550"])
    axes[0].set_title("Class Distribution (Deduplicated Spambase)")
    axes[0].set_ylabel("Email Count")
    for idx, val in enumerate([counts[0], counts[1]]):
        axes[0].text(idx, val + 35, f"{val} ({100*val/len(df_clean):.1f}%)", ha="center", fontweight="bold")

    top_feats = ["char_freq_$", "char_freq_!", "word_freq_free", "word_freq_remove"]
    means_df = df_clean.groupby(TARGET_COLUMN)[top_feats].mean().T
    means_df.columns = ["Ham", "Spam"]
    means_df.plot(kind="bar", ax=axes[1], color=["#2E86AB", "#D64550"])
    axes[1].set_title("Mean Value of Key Discriminative Features")
    axes[1].set_ylabel("Mean Frequency (%)")
    axes[1].tick_params(axis="x", rotation=20)
    plt.tight_layout()
    fig.savefig(figures_dir / "eda_overview.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 2. Capital run-length boxplots (log1p scale)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    for ax, col in zip(axes, CAPITAL_RUN_COLS):
        plot_df = pd.DataFrame(
            {
                "Class": df_clean[TARGET_COLUMN].map({0: "Ham", 1: "Spam"}),
                "log1p(value)": np.log1p(df_clean[col]),
            }
        )
        sns.boxplot(data=plot_df, x="Class", y="log1p(value)", hue="Class", legend=False,
                    palette={"Ham": "#2E86AB", "Spam": "#D64550"}, ax=ax)
        ax.set_title(col.replace("capital_run_length_", "Cap Run: ").title())
    plt.tight_layout()
    fig.savefig(figures_dir / "capital_run_boxplots.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 3. ROC Curves comparison
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    for r in results:
        ax.plot(r["roc_fpr"], r["roc_tpr"], lw=1.8, label=f"{r['model']} (AUC={r['roc_auc']:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves on Stratified Test Set (20%)")
    ax.legend(loc="lower right", fontsize=8.5)
    plt.tight_layout()
    fig.savefig(figures_dir / "roc_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 4. Top 12 Random Forest importances & Logistic Regression coefficients
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    rf_top = sorted(rf_importances.items(), key=lambda kv: kv[1], reverse=True)[:12][::-1]
    axes[0].barh([k for k, _ in rf_top], [v for _, v in rf_top], color="#2E86AB")
    axes[0].set_title("Top 12 Random Forest Feature Importances")
    axes[0].set_xlabel("Gini Importance")

    lr_top = sorted(lr_coefs.items(), key=lambda kv: abs(kv[1]), reverse=True)[:12][::-1]
    colors = ["#D64550" if v > 0 else "#2E86AB" for _, v in lr_top]
    axes[1].barh([k for k, _ in lr_top], [v for _, v in lr_top], color=colors)
    axes[1].axvline(0, color="black", lw=0.8)
    axes[1].set_title("Top 12 Logistic Regression Coefficients (Red=Spam, Blue=Ham)")
    axes[1].set_xlabel("Standardized Coefficient")
    plt.tight_layout()
    fig.savefig(figures_dir / "feature_importance.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def train_and_evaluate(
    csv_path: Path = DEFAULT_DATA_CSV,
    models_dir: Path = MODELS_DIR,
    save_figures: bool = True,
) -> dict[str, Any]:
    """Run full Phase 2-3 training pipeline and persist best model + metrics."""
    models_dir.mkdir(parents=True, exist_ok=True)
    df_clean, dataset_stats = load_clean_dataset(csv_path=csv_path)

    X = df_clean[list(FEATURE_COLUMNS)]
    y = df_clean[TARGET_COLUMN].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    trained_pipelines: dict[str, Pipeline] = {}
    results: list[dict[str, Any]] = []

    for spec in get_model_specs():
        name = spec["name"]
        print(f"Training & tuning {name}...", flush=True)
        preprocessor = build_preprocessor(scale=spec["scale"])
        pipe = Pipeline(steps=[("preprocess", preprocessor), ("clf", spec["estimator"])])

        grid = GridSearchCV(
            estimator=pipe,
            param_grid=spec["param_grid"],
            cv=cv,
            scoring=scoring,
            refit="f1",
            n_jobs=1,
            return_train_score=False,
        )
        grid.fit(X_train, y_train)
        best_pipe = grid.best_estimator_
        trained_pipelines[name] = best_pipe

        best_idx = grid.best_index_
        y_pred = best_pipe.predict(X_test)
        y_prob = best_pipe.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        pr_prec, pr_rec, _ = precision_recall_curve(y_test, y_prob)
        pr_auc = average_precision_score(y_test, y_prob)
        cm = confusion_matrix(y_test, y_pred)

        threshold_sweep = []
        for thr in np.round(np.arange(0.10, 0.96, 0.05), 2):
            y_thr = (y_prob >= thr).astype(int)
            cm_thr = confusion_matrix(y_test, y_thr)
            threshold_sweep.append(
                {
                    "threshold": float(thr),
                    "precision": round(float(precision_score(y_test, y_thr, zero_division=0)), 4),
                    "recall": round(float(recall_score(y_test, y_thr, zero_division=0)), 4),
                    "f1": round(float(f1_score(y_test, y_thr, zero_division=0)), 4),
                    "false_positives": int(cm_thr[0][1]),
                    "false_negatives": int(cm_thr[1][0]),
                }
            )

        # Subsample ROC/PR points cleanly for JSON storage while preserving full shape
        results.append(
            {
                "model": name,
                "best_params": {k.replace("clf__", ""): v for k, v in grid.best_params_.items()},
                "cv_f1_mean": round(float(grid.cv_results_["mean_test_f1"][best_idx]), 4),
                "cv_precision_mean": round(float(grid.cv_results_["mean_test_precision"][best_idx]), 4),
                "cv_roc_auc_mean": round(float(grid.cv_results_["mean_test_roc_auc"][best_idx]), 4),
                "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
                "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
                "f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
                "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
                "pr_auc": round(float(pr_auc), 4),
                "confusion_matrix": cm.tolist(),
                "roc_fpr": [round(float(x), 5) for x in fpr],
                "roc_tpr": [round(float(x), 5) for x in tpr],
                "pr_precision": [round(float(x), 5) for x in pr_prec],
                "pr_recall": [round(float(x), 5) for x in pr_rec],
                "threshold_sweep": threshold_sweep,
            }
        )

    # Sort descending by F1 (tie-break by spam precision, then ROC-AUC)
    results.sort(key=lambda r: (r["f1"], r["precision"], r["roc_auc"]), reverse=True)
    best_entry = results[0]
    best_model_name = best_entry["model"]
    best_pipeline = trained_pipelines[best_model_name]

    # Extract Random Forest feature importances and Logistic Regression coefficients
    rf_pipe = trained_pipelines["Random Forest"]
    rf_feat_names = _transformed_feature_names(rf_pipe.named_steps["preprocess"])
    rf_raw_imp = rf_pipe.named_steps["clf"].feature_importances_
    rf_importances = {
        feat: round(float(imp), 6)
        for feat, imp in sorted(zip(rf_feat_names, rf_raw_imp), key=lambda kv: kv[1], reverse=True)
    }

    lr_pipe = trained_pipelines["Logistic Regression"]
    lr_feat_names = _transformed_feature_names(lr_pipe.named_steps["preprocess"])
    lr_raw_coef = lr_pipe.named_steps["clf"].coef_[0]
    lr_coefs = {
        feat: round(float(c), 6)
        for feat, c in sorted(zip(lr_feat_names, lr_raw_coef), key=lambda kv: abs(kv[1]), reverse=True)
    }

    # Compute training-set class means & stds for per-email local feature explanations
    train_df = X_train.copy()
    train_df[TARGET_COLUMN] = y_train.values
    ham_means = train_df[train_df[TARGET_COLUMN] == 0][list(FEATURE_COLUMNS)].mean().to_dict()
    spam_means = train_df[train_df[TARGET_COLUMN] == 1][list(FEATURE_COLUMNS)].mean().to_dict()
    feat_stds = X_train[list(FEATURE_COLUMNS)].std().replace(0, 1.0).to_dict()

    model_bundle = {
        "model_name": best_model_name,
        "pipeline": best_pipeline,
        "feature_columns": list(FEATURE_COLUMNS),
        "capital_run_cols": list(CAPITAL_RUN_COLS),
        "rf_importances": rf_importances,
        "lr_coefficients": lr_coefs,
        "ham_means": {k: float(v) for k, v in ham_means.items()},
        "spam_means": {k: float(v) for k, v in spam_means.items()},
        "feature_stds": {k: float(v) for k, v in feat_stds.items()},
        "test_metrics": {k: v for k, v in best_entry.items() if k not in {"roc_fpr", "roc_tpr"}},
    }
    joblib.dump(model_bundle, BEST_MODEL_PATH)

    summary_payload = {
        "dataset_stats": {
            **dataset_stats,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "train_spam_count": int(y_train.sum()),
            "test_spam_count": int(y_test.sum()),
        },
        "best_model": best_model_name,
        "models": results,
        "rf_feature_importances": rf_importances,
        "lr_coefficients": lr_coefs,
    }

    with open(EVAL_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    if save_figures:
        _generate_paper_figures(df_clean, results, rf_importances, lr_coefs)

    return summary_payload


if __name__ == "__main__":
    summary = train_and_evaluate()
    print(f"Dataset stats: {summary['dataset_stats']}")
    print(f"Best model: {summary['best_model']}")
    print("\nModel Comparison (Test Set):")
    for m in summary["models"]:
        print(
            f"  {m['model']:25s} | Acc={m['accuracy']:.4f} | Prec={m['precision']:.4f} "
            f"| Rec={m['recall']:.4f} | F1={m['f1']:.4f} | AUC={m['roc_auc']:.4f}"
        )
