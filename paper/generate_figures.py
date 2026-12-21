"""Generate all publication-ready figures for the IEEE conference report."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd
import seaborn as sns

from src.constants import CAPITAL_RUN_COLS, TARGET_COLUMN
from src.preprocessing import load_clean_dataset
from src.train import EVAL_RESULTS_PATH

FIGURES_DIR = ROOT / "paper" / "figures"


def draw_architecture_diagram(out_path: Path) -> None:
    """Create a crisp block diagram of the ML + NVIDIA NIM agentic architecture."""
    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    def add_box(x, y, w, h, title, subtitle, facecolor="#EEF6FA", edgecolor="#2E86AB"):
        box = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.12,rounding_size=0.15",
            facecolor=facecolor, edgecolor=edgecolor, linewidth=1.8,
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center",
                fontsize=9.5, fontweight="bold", color="#1A1A1A")
        ax.text(x + w / 2, y + h * 0.28, subtitle, ha="center", va="center",
                fontsize=7.8, color="#333333")

    def add_arrow(x1, y1, x2, y2, label=""):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>,head_length=6,head_width=3.5",
            color="#444444", linewidth=1.5,
        )
        ax.add_patch(arr)
        if label:
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            ax.text(mx, my + 0.16, label, ha="center", va="bottom",
                    fontsize=7.2, color="#333333", style="italic")

    # Top row: Classical ML Pipeline
    add_box(0.3, 3.3, 2.0, 1.25, "1. Raw Email Input", "EmailInput\n(Pydantic v2)", "#F4F6F9", "#556B82")
    add_box(2.85, 3.3, 2.4, 1.25, "2. Feature Extractor", "Text -> 57 Spambase\nFeatures (src/features.py)", "#EEF6FA", "#2E86AB")
    add_box(5.8, 3.3, 2.35, 1.25, "3. Schema Validation", "SpambaseFeatures\n(Range & Finite Checks)", "#EEF6FA", "#2E86AB")
    add_box(8.7, 3.3, 2.9, 1.25, "4. ML Classifier", "Random Forest Pipeline\n(log1p + AUC=0.9888)", "#E8F5E9", "#2E7D32")

    add_arrow(2.35, 3.92, 2.8, 3.92)
    add_arrow(5.3, 3.92, 5.75, 3.92)
    add_arrow(8.2, 3.92, 8.65, 3.92)

    # Bottom row: Agentic NVIDIA NIM Layer + Streamlit UI
    add_box(8.8, 0.7, 2.8, 1.4, "5. Agent Tools", "classify_email()\nexplain_prediction()", "#FFF8E1", "#E68A00")
    add_box(4.75, 0.7, 3.25, 1.4, "6. NVIDIA NIM Agent", "Llama 3.1 8B Instruct\nTool Calling + 2nd Opinion", "#FDECEC", "#D64550")
    add_box(0.3, 0.7, 3.35, 1.4, "7. Structured Output & UI", "AgentAnalysisResponse (Pydantic)\n3-Tab Streamlit + Follow-up Q&A", "#F3EEFA", "#6C3483")

    add_arrow(10.15, 3.18, 10.15, 2.22, "Prob + Signals")
    add_arrow(8.68, 1.4, 8.12, 1.4, "JSON")
    add_arrow(4.63, 1.4, 3.77, 1.4, "Validated")
    add_arrow(1.3, 3.18, 6.3, 2.22, "Raw Text (2nd Opinion)")

    ax.text(6.0, 4.95, "Hybrid Classical ML + NVIDIA NIM Agentic Spam Detection Architecture",
            ha="center", va="center", fontsize=11.5, fontweight="bold", color="#111111")

    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", font_scale=1.0)

    df_clean, _ = load_clean_dataset()
    with open(EVAL_RESULTS_PATH, "r", encoding="utf-8") as f:
        eval_data = json.load(f)

    results = eval_data["models"]
    rf_importances = eval_data["rf_feature_importances"]
    lr_coefs = eval_data["lr_coefficients"]

    # 1. System Architecture
    draw_architecture_diagram(FIGURES_DIR / "system_architecture.png")

    # 2. EDA Overview (Class distribution + Top separating features)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    counts = df_clean[TARGET_COLUMN].value_counts().sort_index()
    axes[0].bar(["Ham (0)", "Spam (1)"], [counts[0], counts[1]], color=["#2E86AB", "#D64550"])
    axes[0].set_title("Class Distribution (Deduplicated Spambase)")
    axes[0].set_ylabel("Email Count")
    axes[0].set_ylim(0, max(counts) * 1.15)
    for idx, val in enumerate([counts[0], counts[1]]):
        axes[0].text(idx, val + 40, f"{val:,} ({100*val/len(df_clean):.1f}%)",
                     ha="center", fontweight="bold")

    top_feats = ["char_freq_$", "char_freq_!", "word_freq_free", "word_freq_remove"]
    means_df = df_clean.groupby(TARGET_COLUMN)[top_feats].mean().T
    means_df.columns = ["Ham (0)", "Spam (1)"]
    means_df.plot(kind="bar", ax=axes[1], color=["#2E86AB", "#D64550"])
    axes[1].set_title("Mean Value of Key Discriminative Features")
    axes[1].set_ylabel("Mean Frequency (%)")
    axes[1].tick_params(axis="x", rotation=20)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_overview.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 3. Capital run-length box plots (log1p scale)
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
    fig.savefig(FIGURES_DIR / "capital_run_boxplots.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 4. Correlation heatmap of top 12 spam-correlated features
    corrs = df_clean.corr(numeric_only=True)[TARGET_COLUMN].drop(TARGET_COLUMN)
    top_corr_cols = corrs.abs().sort_values(ascending=False).head(12).index.tolist() + [TARGET_COLUMN]
    fig, ax = plt.subplots(figsize=(8.6, 6.8))
    sns.heatmap(
        df_clean[top_corr_cols].corr(),
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        annot_kws={"size": 7.5},
        ax=ax,
    )
    ax.set_title("Correlation Heatmap (Top 12 Spam-Correlated Features)")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "correlation_heatmap.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 5. ROC Curves
    fig, ax = plt.subplots(figsize=(6.8, 5.2))
    for r in results:
        ax.plot(r["roc_fpr"], r["roc_tpr"], lw=1.8, label=f"{r['model']} (AUC={r['roc_auc']:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves on Stratified Test Set (842 Emails)")
    ax.legend(loc="lower right", fontsize=8.3)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "roc_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 6. Confusion Matrices Comparison (RF, GB, LR, MNB)
    selected_models = ["Random Forest", "Gradient Boosting", "Logistic Regression", "Multinomial Naive Bayes"]
    fig, axes = plt.subplots(1, 4, figsize=(13.5, 3.3))
    for ax, mname in zip(axes, selected_models):
        entry = next(m for m in results if m["model"] == mname)
        cm = np.array(entry["confusion_matrix"])
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
            xticklabels=["Ham", "Spam"], yticklabels=["Ham", "Spam"],
            annot_kws={"size": 10, "weight": "bold"},
        )
        ax.set_title(f"{mname}\nPrec={entry['precision']:.4f} | FP={cm[0,1]}", fontsize=9.2)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual" if ax is axes[0] else "")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_matrices.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 7. Feature Importance (RF vs LR)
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
    fig.savefig(FIGURES_DIR / "feature_importance.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("Generated figures:", [p.name for p in sorted(FIGURES_DIR.glob("*.png"))])


if __name__ == "__main__":
    main()
