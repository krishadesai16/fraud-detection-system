"""End-to-end Fraud Detection training, evaluation, and artifact pipeline.

Usage:
    python train.py

Outputs:
    models/fraud_model.joblib          Best fitted scikit-learn Pipeline
    models/model_meta.json             Thresholds, feature schema, metrics, and metadata
    reports/figures/*.png              High-resolution diagnostic and business impact charts
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    IsolationForest,
    RandomForestClassifier,
)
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
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils import resample

warnings.filterwarnings("ignore", category=FutureWarning)

# ---------------------------------------------------------------------------
# Configuration & Constants
# ---------------------------------------------------------------------------
SEED = 42
TEST_SIZE = 0.25
N_SPLITS = 5

COST_FN = 200  # Missed fraud (false negative) cost in USD
COST_FP = 5    # Manual review (false positive) cost in USD
BLOCK_THRESHOLD = 0.60  # Risk >= 60% -> automatic BLOCK

DATA_PATH = Path("data/transactions_project.csv")
MODELS_DIR = Path("models")
FIGURES_DIR = Path("reports/figures")

TARGET_COL = "fraud"
ID_COL = "txn_id"
CAT_COLS = ["merchant_category", "payment_method", "device_type"]
IMPUTE_COLS = ["account_age_days", "distance_from_home_km", "ip_risk_score"]

# Consistent portfolio visual palette
NAVY = "#1B2A4A"
SLATE = "#4A607A"
TEAL = "#1B998B"
CORAL = "#E63946"
AMBER = "#F4A261"
LIGHT_BG = "#F8FAFC"


# ---------------------------------------------------------------------------
# Styling Helper
# ---------------------------------------------------------------------------
def configure_plot_style() -> None:
    """Configure a clean, publication-ready Matplotlib/Seaborn theme."""
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": LIGHT_BG,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.8,
            "axes.titleweight": "bold",
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "grid.color": "#E2E8F0",
            "grid.linewidth": 0.7,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "font.family": "DejaVu Sans",
        }
    )


# ---------------------------------------------------------------------------
# Data Loading, Cleaning, and Feature Engineering
# ---------------------------------------------------------------------------
def load_and_clean_data(path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load and clean transactions following the exact required order.

    Cleaning order:
        1. Drop exact duplicate rows (keep="first", reset index).
        2. Standardize merchant_category with .str.strip().str.title().
        3. Remove impossible rows where amount_usd <= 0 or account_age_days < 0.
        4. Impute missing values in account_age_days, distance_from_home_km,
           and ip_risk_score using the median.
        5. Engineer feature: amount_ratio = amount_usd / avg_amount_30d.
    """
    raw_df = pd.read_csv(path)
    raw_rows = len(raw_df)

    # Step 1: Drop exact duplicates
    df = raw_df.drop_duplicates(keep="first").reset_index(drop=True)
    duplicates_dropped = raw_rows - len(df)

    # Step 2: Standardize merchant_category
    df["merchant_category"] = df["merchant_category"].str.strip().str.title()

    # Step 3: Remove impossible rows
    invalid_amount = int((df["amount_usd"] <= 0).sum())
    invalid_age = int((df["account_age_days"] < 0).sum())
    impossible_mask = (df["amount_usd"] <= 0) | (df["account_age_days"] < 0)
    impossible_dropped = int(impossible_mask.sum())
    df = df.loc[~impossible_mask].reset_index(drop=True)

    # Step 4: Median imputation for missing values
    missing_before = {col: int(df[col].isna().sum()) for col in IMPUTE_COLS}
    imputation_medians: dict[str, float] = {}
    for col in IMPUTE_COLS:
        median_val = float(df[col].median())
        imputation_medians[col] = round(median_val, 4)
        df[col] = df[col].fillna(median_val)

    # Step 5: Engineer amount_ratio feature
    df["amount_ratio"] = df["amount_usd"] / df["avg_amount_30d"]

    summary = {
        "raw_rows": int(raw_rows),
        "duplicates_dropped": int(duplicates_dropped),
        "invalid_amount_rows": invalid_amount,
        "invalid_account_age_rows": invalid_age,
        "impossible_rows_dropped": impossible_dropped,
        "missing_imputed": missing_before,
        "imputation_medians": imputation_medians,
        "clean_rows": int(len(df)),
        "fraud_count": int(df[TARGET_COL].sum()),
        "legit_count": int((df[TARGET_COL] == 0).sum()),
        "fraud_rate": round(float(df[TARGET_COL].mean()), 6),
    }
    return df, summary


def make_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    """Return a fresh ColumnTransformer per model so no fitted state leaks."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ],
        remainder="drop",
    )


def oversample_minority(
    X: pd.DataFrame, y: pd.Series, seed: int = SEED
) -> tuple[pd.DataFrame, pd.Series]:
    """Randomly oversample the minority class using sklearn.utils.resample only."""
    df_tmp = X.copy()
    df_tmp[TARGET_COL] = y.values
    majority = df_tmp[df_tmp[TARGET_COL] == 0]
    minority = df_tmp[df_tmp[TARGET_COL] == 1]

    minority_upsampled = resample(
        minority,
        replace=True,
        n_samples=len(majority),
        random_state=seed,
    )
    balanced = (
        pd.concat([majority, minority_upsampled], axis=0)
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )
    return balanced.drop(columns=[TARGET_COL]), balanced[TARGET_COL]


# ---------------------------------------------------------------------------
# Metrics & Cost Calculations
# ---------------------------------------------------------------------------
def compute_binary_metrics(
    y_true: np.ndarray | pd.Series,
    y_scores: np.ndarray,
    threshold: float = 0.50,
    y_pred_override: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute classification, ranking, and financial cost metrics."""
    y_pred = (
        y_pred_override
        if y_pred_override is not None
        else (y_scores >= threshold).astype(int)
    )
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    total_cost = int(fn * COST_FN + fp * COST_FP)

    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_scores)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_scores)), 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "total_cost": total_cost,
    }


def optimize_threshold(
    y_true: np.ndarray | pd.Series,
    oof_probs: np.ndarray,
) -> tuple[float, pd.DataFrame]:
    """Search thresholds in [0.02, 0.94] to minimize expected fraud cost."""
    thresholds = np.round(np.arange(0.02, 0.96, 0.02), 2)
    rows = []
    for thr in thresholds:
        y_pred = (oof_probs >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        fn_cost = int(fn * COST_FN)
        fp_cost = int(fp * COST_FP)
        rows.append(
            {
                "threshold": float(thr),
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
                "fn_cost": fn_cost,
                "fp_cost": fp_cost,
                "total_cost": fn_cost + fp_cost,
                "precision": float(precision_score(y_true, y_pred, zero_division=0)),
                "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            }
        )
    curve_df = pd.DataFrame(rows)
    best_idx = curve_df["total_cost"].idxmin()
    optimal_thr = float(curve_df.loc[best_idx, "threshold"])
    return optimal_thr, curve_df


def assign_action(prob: float, optimal_threshold: float) -> str:
    """Three-tier decision rule based on risk percentage."""
    risk = prob * 100.0
    if risk >= BLOCK_THRESHOLD * 100.0:
        return "BLOCK"
    if risk >= optimal_threshold * 100.0:
        return "REVIEW"
    return "APPROVE"


# ---------------------------------------------------------------------------
# Visualization Functions
# ---------------------------------------------------------------------------
def plot_class_imbalance(df: pd.DataFrame, out_path: Path) -> None:
    """Save class imbalance figure with both raw counts and percentages."""
    counts = df[TARGET_COL].value_counts().sort_index()
    total = counts.sum()
    labels = ["Legitimate (0)", "Fraud (1)"]
    values = [int(counts[0]), int(counts[1])]
    pcts = [v / total * 100 for v in values]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4), gridspec_kw={"width_ratios": [1.3, 1]})
    colors = [NAVY, CORAL]

    bars = ax1.bar(labels, values, color=colors, width=0.58, edgecolor="white", linewidth=1.2)
    ax1.set_title("Transaction Class Distribution", pad=12)
    ax1.set_ylabel("Number of Transactions")
    ax1.yaxis.set_major_formatter(mtick.StrMethodFormatter("{x:,.0f}"))
    ax1.set_ylim(0, max(values) * 1.18)
    for bar, val, pct in zip(bars, values, pcts):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(values) * 0.025,
            f"{val:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=10.5,
            color=NAVY,
        )

    # Right panel: ratio callout bar (log scale makes minority visible)
    bars2 = ax2.bar(labels, values, color=colors, width=0.55, edgecolor="white", linewidth=1.2)
    ax2.set_yscale("log")
    ax2.set_title("Log-Scale View (1 : 59 Ratio)", pad=12)
    ax2.set_ylabel("Transactions (Log Scale)")
    ax2.set_ylim(100, max(values) * 2.5)
    for bar, val in zip(bars2, values):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val * 1.25,
            f"{val:,}",
            ha="center",
            va="bottom",
            fontweight="bold",
            fontsize=10,
            color=NAVY,
        )

    ratio = values[0] / max(values[1], 1)
    fig.suptitle(
        f"Severe Class Imbalance: Only {pcts[1]:.2f}% Fraud (1 Fraud per {ratio:.0f} Legitimate Transactions)",
        fontsize=13.5,
        fontweight="bold",
        y=1.03,
        color=NAVY,
    )
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_fraud_rate_category_hour(df: pd.DataFrame, out_path: Path) -> None:
    """Save side-by-side fraud rate charts by merchant category and hour of day."""
    overall_rate = df[TARGET_COL].mean() * 100

    cat_stats = (
        df.groupby("merchant_category")[TARGET_COL]
        .agg(count="count", fraud_count="sum", rate="mean")
        .assign(rate_pct=lambda d: d["rate"] * 100)
        .sort_values("rate_pct", ascending=True)
    )

    hour_stats = (
        df.groupby("hour")[TARGET_COL]
        .agg(count="count", fraud_count="sum", rate="mean")
        .assign(rate_pct=lambda d: d["rate"] * 100)
        .reset_index()
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Category horizontal bar chart
    bar_colors = [CORAL if r >= 3.0 else (AMBER if r >= overall_rate else SLATE) for r in cat_stats["rate_pct"]]
    bars = ax1.barh(cat_stats.index, cat_stats["rate_pct"], color=bar_colors, height=0.68, edgecolor="white")
    ax1.axvline(overall_rate, color=NAVY, linestyle="--", linewidth=1.3, label=f"Overall ({overall_rate:.2f}%)")
    ax1.set_title("Fraud Rate by Merchant Category", pad=10)
    ax1.set_xlabel("Fraud Rate (%)")
    ax1.set_xlim(0, cat_stats["rate_pct"].max() * 1.28)
    ax1.legend(loc="lower right", frameon=True, facecolor="white")
    for bar, (_, row) in zip(bars, cat_stats.iterrows()):
        ax1.text(
            bar.get_width() + 0.18,
            bar.get_y() + bar.get_height() / 2,
            f"{row['rate_pct']:.2f}%  (n={int(row['count']):,})",
            va="center",
            ha="left",
            fontsize=8.8,
            color=NAVY,
            fontweight="semibold",
        )

    # Hour of day line + shaded area chart
    ax2.plot(
        hour_stats["hour"],
        hour_stats["rate_pct"],
        color=CORAL,
        linewidth=2.4,
        marker="o",
        markersize=5.5,
        markerfacecolor="white",
        markeredgewidth=1.8,
        label="Hourly Fraud Rate",
    )
    ax2.fill_between(hour_stats["hour"], hour_stats["rate_pct"], alpha=0.14, color=CORAL)
    ax2.axhline(overall_rate, color=NAVY, linestyle="--", linewidth=1.3, label=f"Overall ({overall_rate:.2f}%)")
    ax2.set_title("Fraud Rate by Hour of Day", pad=10)
    ax2.set_xlabel("Hour of Day (0–23)")
    ax2.set_ylabel("Fraud Rate (%)")
    ax2.set_xticks(range(0, 24, 2))
    ax2.set_xlim(-0.5, 23.5)
    ax2.set_ylim(0, hour_stats["rate_pct"].max() * 1.22)
    ax2.legend(loc="upper right", frameon=True, facecolor="white")

    # Highlight peak hour
    peak_row = hour_stats.loc[hour_stats["rate_pct"].idxmax()]
    ax2.annotate(
        f"Peak: {int(peak_row['hour']):02d}:00 ({peak_row['rate_pct']:.2f}%)",
        xy=(peak_row["hour"], peak_row["rate_pct"]),
        xytext=(peak_row["hour"] + 2.2, peak_row["rate_pct"] * 1.04),
        arrowprops={"arrowstyle": "->", "color": NAVY, "lw": 1.2},
        fontsize=9,
        fontweight="bold",
        color=NAVY,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#CBD5E1"},
    )

    fig.suptitle(
        "Where Fraud Concentrates: High-Risk Categories & Late-Night Activity",
        fontsize=14,
        fontweight="bold",
        y=1.02,
        color=NAVY,
    )
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_cost_vs_threshold(
    curve_df: pd.DataFrame,
    optimal_threshold: float,
    out_path: Path,
) -> None:
    """Plot out-of-fold business cost vs. probability threshold with FN/FP breakdown."""
    opt_row = curve_df.loc[curve_df["threshold"] == optimal_threshold].iloc[0]
    default_idx = (curve_df["threshold"] - 0.50).abs().idxmin()
    def_row = curve_df.loc[default_idx]
    savings = def_row["total_cost"] - opt_row["total_cost"]
    savings_pct = savings / def_row["total_cost"] * 100 if def_row["total_cost"] > 0 else 0.0

    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    ax.plot(curve_df["threshold"], curve_df["total_cost"], color=NAVY, linewidth=2.6, label="Total Cost (FN + FP)")
    ax.plot(curve_df["threshold"], curve_df["fn_cost"], color=CORAL, linewidth=1.7, linestyle="--", alpha=0.85, label=f"Missed Fraud Cost (FN × ${COST_FN})")
    ax.plot(curve_df["threshold"], curve_df["fp_cost"], color=TEAL, linewidth=1.7, linestyle=":", alpha=0.95, label=f"Review Cost (FP × ${COST_FP})")

    ax.axvline(optimal_threshold, color=TEAL, linestyle="-", linewidth=1.5, alpha=0.75)
    ax.scatter([optimal_threshold], [opt_row["total_cost"]], color=TEAL, s=110, zorder=5, edgecolor="white", linewidth=1.5)
    ax.annotate(
        f"Optimal: {optimal_threshold:.2f}\nCost: ${opt_row['total_cost']:,.0f}",
        xy=(optimal_threshold, opt_row["total_cost"]),
        xytext=(optimal_threshold + 0.08, opt_row["total_cost"] + curve_df["total_cost"].max() * 0.14),
        arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 1.4},
        fontsize=9.5,
        fontweight="bold",
        color=TEAL,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": TEAL},
    )

    ax.axvline(0.50, color=AMBER, linestyle="-", linewidth=1.5, alpha=0.75)
    ax.scatter([def_row["threshold"]], [def_row["total_cost"]], color=AMBER, s=110, zorder=5, edgecolor="white", linewidth=1.5)
    ax.annotate(
        f"Default: 0.50\nCost: ${def_row['total_cost']:,.0f}",
        xy=(def_row["threshold"], def_row["total_cost"]),
        xytext=(0.56, def_row["total_cost"] - curve_df["total_cost"].max() * 0.18),
        arrowprops={"arrowstyle": "->", "color": "#C27803", "lw": 1.4},
        fontsize=9.5,
        fontweight="bold",
        color="#92400E",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": AMBER},
    )

    ax.set_title(
        f"Expected Business Cost vs. Decision Threshold (Out-of-Fold Training Set)\n"
        f"FN = ${COST_FN}, FP = ${COST_FP}  |  OOF Savings vs. 0.50: ${savings:,.0f} ({savings_pct:.1f}% lower)",
        pad=12,
    )
    ax.set_xlabel("Fraud Probability Threshold")
    ax.set_ylabel("Total Cost (USD)")
    ax.yaxis.set_major_formatter(mtick.StrMethodFormatter("${x:,.0f}"))
    ax.set_xlim(0.0, 0.96)
    ax.set_ylim(0, curve_df["total_cost"].max() * 1.12)
    ax.legend(loc="lower right", frameon=True, facecolor="white")

    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def prettify_feature_name(raw_name: str) -> str:
    """Convert ColumnTransformer feature names into clean, readable labels."""
    name = raw_name.replace("num__", "").replace("cat__", "")
    for cat in CAT_COLS:
        prefix = f"{cat}_"
        if name.startswith(prefix):
            val = name[len(prefix):]
            return f"{cat.replace('_', ' ').title()}: {val}"
    return name.replace("_", " ").title().replace("Usd", "USD").replace("Km", "km").replace("Ip ", "IP ").replace("24H", "24h").replace("30D", "30d")


def extract_feature_importances(pipeline: Pipeline, top_n: int = 15) -> pd.DataFrame:
    """Extract normalized feature importances from a fitted sklearn Pipeline."""
    pre = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["model"]
    raw_names = pre.get_feature_names_out()

    if hasattr(clf, "feature_importances_"):
        raw_vals = np.asarray(clf.feature_importances_, dtype=float)
        metric_label = "Feature Importance"
    elif hasattr(clf, "coef_"):
        raw_vals = np.abs(np.asarray(clf.coef_, dtype=float)).ravel()
        metric_label = "Normalized |Coefficient|"
    else:
        raise ValueError(f"Model {type(clf).__name__} lacks feature importances/coefficients.")

    total = raw_vals.sum()
    norm_vals = raw_vals / total if total > 0 else raw_vals

    imp_df = (
        pd.DataFrame(
            {
                "raw_feature": raw_names,
                "feature": [prettify_feature_name(n) for n in raw_names],
                "importance": norm_vals,
                "metric_label": metric_label,
            }
        )
        .sort_values("importance", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    return imp_df


def plot_feature_importances(imp_df: pd.DataFrame, model_name: str, out_path: Path) -> None:
    """Plot top feature importances for the winning model."""
    plot_df = imp_df.sort_values("importance", ascending=True)
    metric_label = plot_df["metric_label"].iloc[0]

    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    palette = [TEAL if i >= len(plot_df) - 3 else SLATE for i in range(len(plot_df))]
    bars = ax.barh(plot_df["feature"], plot_df["importance"] * 100, color=palette, height=0.72, edgecolor="white")

    ax.set_title(f"Top {len(plot_df)} Fraud Risk Drivers — {model_name}", pad=12)
    ax.set_xlabel(f"Relative {metric_label} (%)")
    ax.set_xlim(0, plot_df["importance"].max() * 122)
    for bar, val in zip(bars, plot_df["importance"] * 100):
        ax.text(
            bar.get_width() + 0.3,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%",
            va="center",
            ha="left",
            fontsize=9,
            fontweight="semibold",
            color=NAVY,
        )

    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_model_comparison(results_df: pd.DataFrame, best_model_name: str, out_path: Path) -> None:
    """Plot CV PR-AUC vs Test PR-AUC & ROC-AUC across all candidate models."""
    plot_df = results_df.sort_values("cv_pr_auc", ascending=True)
    y_pos = np.arange(len(plot_df))
    height = 0.27

    fig, ax = plt.subplots(figsize=(11.2, 5.8))
    b1 = ax.barh(y_pos - height, plot_df["cv_pr_auc"], height, label="5-Fold CV PR-AUC", color=NAVY)
    b2 = ax.barh(y_pos, plot_df["test_pr_auc"], height, label="Test PR-AUC", color=TEAL)
    b3 = ax.barh(y_pos + height, plot_df["test_roc_auc"], height, label="Test ROC-AUC", color=AMBER)

    labels = [f"★ {m}" if m == best_model_name else m for m in plot_df["model"]]
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontweight="semibold")
    ax.set_xlim(0, 1.09)
    ax.set_xlabel("Score (Higher is Better)")
    ax.set_title("Model Benchmark: PR-AUC (Primary for Imbalanced Fraud) vs. ROC-AUC", pad=32)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=3,
        frameon=True,
        facecolor="white",
    )

    for bars in (b1, b2, b3):
        for bar in bars:
            w = bar.get_width()
            ax.text(w + 0.01, bar.get_y() + bar.get_height() / 2, f"{w:.3f}", va="center", fontsize=8, color=NAVY)

    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_pr_roc_curves(
    y_test: pd.Series,
    test_scores_map: dict[str, np.ndarray],
    best_model_name: str,
    optimal_threshold: float,
    out_path: Path,
) -> None:
    """Save Precision-Recall and ROC curves on the held-out test set."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2))
    palette = {
        best_model_name: TEAL,
        "Gradient Boosting": NAVY,
        "Random Forest": "#3B82F6",
        "Logistic Regression (Balanced)": AMBER,
        "Logistic Regression (Plain)": SLATE,
        "Isolation Forest": CORAL,
    }

    for name, scores in test_scores_map.items():
        if name not in palette and name != best_model_name:
            continue
        color = palette.get(name, SLATE)
        lw = 2.6 if name == best_model_name else 1.5
        alpha = 1.0 if name == best_model_name else 0.78

        prec, rec, _ = precision_recall_curve(y_test, scores)
        ap = average_precision_score(y_test, scores)
        ax1.plot(rec, prec, color=color, linewidth=lw, alpha=alpha, label=f"{name} (AP={ap:.3f})")

        fpr, tpr, _ = roc_curve(y_test, scores)
        auc = roc_auc_score(y_test, scores)
        ax2.plot(fpr, tpr, color=color, linewidth=lw, alpha=alpha, label=f"{name} (AUC={auc:.3f})")

    # Mark operating points for best model
    best_scores = test_scores_map[best_model_name]
    for thr, lbl, marker, col in [
        (0.50, "Default 0.50", "s", AMBER),
        (optimal_threshold, f"Optimal {optimal_threshold:.2f}", "o", CORAL),
    ]:
        y_pred = (best_scores >= thr).astype(int)
        p = precision_score(y_test, y_pred, zero_division=0)
        r = recall_score(y_test, y_pred, zero_division=0)
        ax1.scatter([r], [p], s=95, marker=marker, color=col, edgecolor="white", linewidth=1.3, zorder=6, label=lbl)

    baseline = float(y_test.mean())
    ax1.axhline(baseline, color="#94A3B8", linestyle="--", linewidth=1.1, label=f"No-Skill ({baseline:.3f})")
    ax1.set_title("Precision-Recall Curves (Test Set)", pad=10)
    ax1.set_xlabel("Recall")
    ax1.set_ylabel("Precision")
    ax1.set_xlim(0, 1.02)
    ax1.set_ylim(0, 1.02)
    ax1.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white")

    ax2.plot([0, 1], [0, 1], color="#94A3B8", linestyle="--", linewidth=1.1, label="Random (0.500)")
    ax2.set_title("ROC Curves (Test Set)", pad=10)
    ax2.set_xlabel("False Positive Rate")
    ax2.set_ylabel("True Positive Rate")
    ax2.set_xlim(0, 1.0)
    ax2.set_ylim(0, 1.02)
    ax2.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white")

    fig.suptitle(
        "Held-Out Test Discrimination & Cost-Optimal Operating Point",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
        color=NAVY,
    )
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    configure_plot_style()

    print("=" * 72)
    print("FRAUD DETECTION SYSTEM — TRAINING & EVALUATION PIPELINE")
    print("=" * 72)

    # 1. Load & Clean Data
    df, cleaning_summary = load_and_clean_data(DATA_PATH)
    print(f"\n[1/6] Data Cleaning Complete:")
    print(f"      Raw rows: {cleaning_summary['raw_rows']:,}")
    print(f"      Duplicates dropped: {cleaning_summary['duplicates_dropped']:,}")
    print(f"      Impossible rows dropped: {cleaning_summary['impossible_rows_dropped']:,}")
    print(f"      Clean rows: {cleaning_summary['clean_rows']:,} "
          f"(Fraud: {cleaning_summary['fraud_count']:,} | {cleaning_summary['fraud_rate']*100:.2f}%)")

    # Define feature lists strictly per requirements
    num_cols = [c for c in df.columns if c not in [ID_COL, TARGET_COL] + CAT_COLS]
    raw_cols = [c for c in df.columns if c not in [ID_COL, TARGET_COL, "amount_ratio"]]
    assert len(num_cols) == 14, f"Expected 14 numeric columns, got {len(num_cols)}: {num_cols}"

    X = df[num_cols + CAT_COLS]
    y = df[TARGET_COL]

    # Save EDA figures
    plot_class_imbalance(df, FIGURES_DIR / "class_imbalance.png")
    plot_fraud_rate_category_hour(df, FIGURES_DIR / "fraud_rate_category_hour.png")

    # 2. Stratified Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y
    )
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    print(f"\n[2/6] Stratified Split: Train={len(X_train):,} ({int(y_train.sum())} fraud), "
          f"Test={len(X_test):,} ({int(y_test.sum())} fraud)")

    # 3. Compare Baseline Models
    print(f"\n[3/6] Evaluating Models with {N_SPLITS}-Fold Stratified CV (PR-AUC)...")
    model_results: list[dict[str, Any]] = []
    fitted_pipelines: dict[str, Pipeline] = {}
    test_scores_map: dict[str, np.ndarray] = {}

    standard_models: dict[str, Any] = {
        "Logistic Regression (Plain)": LogisticRegression(max_iter=1000, random_state=SEED),
        "Logistic Regression (Balanced)": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=SEED
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            random_state=SEED,
            n_jobs=2,
        ),
        "Gradient Boosting": GradientBoostingClassifier(random_state=SEED),
    }

    for name, estimator in standard_models.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", make_preprocessor(num_cols, CAT_COLS)),
                ("model", estimator),
            ]
        )
        cv_scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring={"pr_auc": "average_precision", "roc_auc": "roc_auc"},
            n_jobs=2,
        )
        pipe.fit(X_train, y_train)
        probs = pipe.predict_proba(X_test)[:, 1]
        test_m = compute_binary_metrics(y_test, probs, threshold=0.50)

        fitted_pipelines[name] = pipe
        test_scores_map[name] = probs
        model_results.append(
            {
                "model": name,
                "cv_pr_auc": round(float(cv_scores["test_pr_auc"].mean()), 4),
                "cv_pr_auc_std": round(float(cv_scores["test_pr_auc"].std()), 4),
                "cv_roc_auc": round(float(cv_scores["test_roc_auc"].mean()), 4),
                "test_accuracy": test_m["accuracy"],
                "test_precision": test_m["precision"],
                "test_recall": test_m["recall"],
                "test_f1": test_m["f1"],
                "test_pr_auc": test_m["pr_auc"],
                "test_roc_auc": test_m["roc_auc"],
                "test_cost_at_050": test_m["total_cost"],
            }
        )
        print(f"      - {name:<35} CV PR-AUC={cv_scores['test_pr_auc'].mean():.4f} "
              f"± {cv_scores['test_pr_auc'].std():.4f} | Test PR-AUC={test_m['pr_auc']:.4f} | "
              f"Test ROC-AUC={test_m['roc_auc']:.4f}")

    # 3b. Logistic Regression (Oversampled training set only via sklearn.utils.resample)
    os_pr_aucs, os_roc_aucs = [], []
    for fold_idx, (tr_idx, val_idx) in enumerate(cv.split(X_train, y_train)):
        X_tr_fold, y_tr_fold = X_train.iloc[tr_idx], y_train.iloc[tr_idx]
        X_val_fold, y_val_fold = X_train.iloc[val_idx], y_train.iloc[val_idx]
        X_tr_os, y_tr_os = oversample_minority(X_tr_fold, y_tr_fold, seed=SEED + fold_idx)

        fold_pipe = Pipeline(
            steps=[
                ("preprocessor", make_preprocessor(num_cols, CAT_COLS)),
                ("model", LogisticRegression(max_iter=1000, random_state=SEED)),
            ]
        )
        fold_pipe.fit(X_tr_os, y_tr_os)
        val_probs = fold_pipe.predict_proba(X_val_fold)[:, 1]
        os_pr_aucs.append(average_precision_score(y_val_fold, val_probs))
        os_roc_aucs.append(roc_auc_score(y_val_fold, val_probs))

    X_train_os, y_train_os = oversample_minority(X_train, y_train, seed=SEED)
    lr_os_pipe = Pipeline(
        steps=[
            ("preprocessor", make_preprocessor(num_cols, CAT_COLS)),
            ("model", LogisticRegression(max_iter=1000, random_state=SEED)),
        ]
    )
    lr_os_pipe.fit(X_train_os, y_train_os)
    lr_os_probs = lr_os_pipe.predict_proba(X_test)[:, 1]
    lr_os_test_m = compute_binary_metrics(y_test, lr_os_probs, threshold=0.50)

    os_name = "Logistic Regression (Oversampled)"
    fitted_pipelines[os_name] = lr_os_pipe
    test_scores_map[os_name] = lr_os_probs
    model_results.append(
        {
            "model": os_name,
            "cv_pr_auc": round(float(np.mean(os_pr_aucs)), 4),
            "cv_pr_auc_std": round(float(np.std(os_pr_aucs)), 4),
            "cv_roc_auc": round(float(np.mean(os_roc_aucs)), 4),
            "test_accuracy": lr_os_test_m["accuracy"],
            "test_precision": lr_os_test_m["precision"],
            "test_recall": lr_os_test_m["recall"],
            "test_f1": lr_os_test_m["f1"],
            "test_pr_auc": lr_os_test_m["pr_auc"],
            "test_roc_auc": lr_os_test_m["roc_auc"],
            "test_cost_at_050": lr_os_test_m["total_cost"],
        }
    )
    print(f"      - {os_name:<35} CV PR-AUC={np.mean(os_pr_aucs):.4f} "
          f"± {np.std(os_pr_aucs):.4f} | Test PR-AUC={lr_os_test_m['pr_auc']:.4f} | "
          f"Test ROC-AUC={lr_os_test_m['roc_auc']:.4f}")

    # 3c. Isolation Forest (unsupervised anomaly detection)
    iso_pr_aucs, iso_roc_aucs = [], []
    contamination_rate = float(y_train.mean())
    for tr_idx, val_idx in cv.split(X_train, y_train):
        X_tr_fold = X_train.iloc[tr_idx]
        X_val_fold, y_val_fold = X_train.iloc[val_idx], y_train.iloc[val_idx]
        fold_pre = make_preprocessor(num_cols, CAT_COLS)
        X_tr_t = fold_pre.fit_transform(X_tr_fold)
        X_val_t = fold_pre.transform(X_val_fold)

        iso = IsolationForest(
            n_estimators=200,
            contamination=float(y_train.iloc[tr_idx].mean()),
            random_state=SEED,
            n_jobs=2,
        )
        iso.fit(X_tr_t)
        val_scores = -iso.score_samples(X_val_t)
        iso_pr_aucs.append(average_precision_score(y_val_fold, val_scores))
        iso_roc_aucs.append(roc_auc_score(y_val_fold, val_scores))

    iso_pre = make_preprocessor(num_cols, CAT_COLS)
    X_train_t = iso_pre.fit_transform(X_train)
    X_test_t = iso_pre.transform(X_test)
    iso_model = IsolationForest(
        n_estimators=200,
        contamination=contamination_rate,
        random_state=SEED,
        n_jobs=2,
    )
    iso_model.fit(X_train_t)
    iso_test_scores = -iso_model.score_samples(X_test_t)
    iso_test_pred = (iso_model.predict(X_test_t) == -1).astype(int)
    iso_test_m = compute_binary_metrics(
        y_test, iso_test_scores, threshold=contamination_rate, y_pred_override=iso_test_pred
    )

    iso_name = "Isolation Forest"
    test_scores_map[iso_name] = iso_test_scores
    model_results.append(
        {
            "model": iso_name,
            "cv_pr_auc": round(float(np.mean(iso_pr_aucs)), 4),
            "cv_pr_auc_std": round(float(np.std(iso_pr_aucs)), 4),
            "cv_roc_auc": round(float(np.mean(iso_roc_aucs)), 4),
            "test_accuracy": iso_test_m["accuracy"],
            "test_precision": iso_test_m["precision"],
            "test_recall": iso_test_m["recall"],
            "test_f1": iso_test_m["f1"],
            "test_pr_auc": iso_test_m["pr_auc"],
            "test_roc_auc": iso_test_m["roc_auc"],
            "test_cost_at_050": iso_test_m["total_cost"],
        }
    )
    print(f"      - {iso_name:<35} CV PR-AUC={np.mean(iso_pr_aucs):.4f} "
          f"± {np.std(iso_pr_aucs):.4f} | Test PR-AUC={iso_test_m['pr_auc']:.4f} | "
          f"Test ROC-AUC={iso_test_m['roc_auc']:.4f}")

    # 4. Hyperparameter Tuning — GridSearchCV on Random Forest
    print("\n[4/6] Tuning Random Forest via GridSearchCV (average_precision)...")
    rf_pipe = Pipeline(
        steps=[
            ("preprocessor", make_preprocessor(num_cols, CAT_COLS)),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=200,
                    class_weight="balanced_subsample",
                    random_state=SEED,
                    n_jobs=2,
                ),
            ),
        ]
    )
    param_grid = {
        "model__max_depth": [6, 10, 14],
        "model__min_samples_leaf": [10, 20, 40],
    }
    grid_search = GridSearchCV(
        estimator=rf_pipe,
        param_grid=param_grid,
        scoring="average_precision",
        cv=cv,
        n_jobs=2,
        refit=True,
    )
    grid_search.fit(X_train, y_train)
    best_rf_pipe = grid_search.best_estimator_
    best_rf_params = {
        k.replace("model__", ""): v for k, v in grid_search.best_params_.items()
    }
    best_rf_cv_scores = cross_validate(
        best_rf_pipe,
        X_train,
        y_train,
        cv=cv,
        scoring={"pr_auc": "average_precision", "roc_auc": "roc_auc"},
        n_jobs=2,
    )
    rf_tuned_probs = best_rf_pipe.predict_proba(X_test)[:, 1]
    rf_tuned_test_m = compute_binary_metrics(y_test, rf_tuned_probs, threshold=0.50)

    tuned_name = "Random Forest (Tuned)"
    fitted_pipelines[tuned_name] = best_rf_pipe
    test_scores_map[tuned_name] = rf_tuned_probs
    model_results.append(
        {
            "model": tuned_name,
            "cv_pr_auc": round(float(grid_search.best_score_), 4),
            "cv_pr_auc_std": round(float(best_rf_cv_scores["test_pr_auc"].std()), 4),
            "cv_roc_auc": round(float(best_rf_cv_scores["test_roc_auc"].mean()), 4),
            "test_accuracy": rf_tuned_test_m["accuracy"],
            "test_precision": rf_tuned_test_m["precision"],
            "test_recall": rf_tuned_test_m["recall"],
            "test_f1": rf_tuned_test_m["f1"],
            "test_pr_auc": rf_tuned_test_m["pr_auc"],
            "test_roc_auc": rf_tuned_test_m["roc_auc"],
            "test_cost_at_050": rf_tuned_test_m["total_cost"],
        }
    )
    print(f"      Best RF Params: {best_rf_params}")
    print(f"      - {tuned_name:<35} CV PR-AUC={grid_search.best_score_:.4f} "
          f"± {best_rf_cv_scores['test_pr_auc'].std():.4f} | Test PR-AUC={rf_tuned_test_m['pr_auc']:.4f} | "
          f"Test ROC-AUC={rf_tuned_test_m['roc_auc']:.4f}")

    # Select best supervised probabilistic model by CV PR-AUC
    results_df = pd.DataFrame(model_results)
    supervised_df = results_df[results_df["model"] != iso_name].sort_values(
        "cv_pr_auc", ascending=False
    )
    best_model_name = str(supervised_df.iloc[0]["model"])
    best_pipeline = fitted_pipelines[best_model_name]
    best_test_probs = test_scores_map[best_model_name]

    print(f"\n      >>> Selected Best Model (highest CV PR-AUC): {best_model_name}")

    # 5. Cost-Based Threshold Optimization (Out-of-Fold on Training Set Only!)
    print("\n[5/6] Optimizing Decision Threshold on Out-of-Fold Training Probabilities...")
    if best_model_name == os_name:
        oof_probs = np.zeros(len(X_train), dtype=float)
        for fold_idx, (tr_idx, val_idx) in enumerate(cv.split(X_train, y_train)):
            X_tr_os, y_tr_os = oversample_minority(
                X_train.iloc[tr_idx], y_train.iloc[tr_idx], seed=SEED + fold_idx
            )
            fold_pipe = Pipeline(
                steps=[
                    ("preprocessor", make_preprocessor(num_cols, CAT_COLS)),
                    ("model", LogisticRegression(max_iter=1000, random_state=SEED)),
                ]
            )
            fold_pipe.fit(X_tr_os, y_tr_os)
            oof_probs[val_idx] = fold_pipe.predict_proba(X_train.iloc[val_idx])[:, 1]
    else:
        oof_probs = cross_val_predict(
            best_pipeline,
            X_train,
            y_train,
            cv=cv,
            method="predict_proba",
            n_jobs=2,
        )[:, 1]

    optimal_threshold, cost_curve_df = optimize_threshold(y_train, oof_probs)
    oof_opt_row = cost_curve_df.loc[cost_curve_df["threshold"] == optimal_threshold].iloc[0]
    oof_def_row = cost_curve_df.loc[(cost_curve_df["threshold"] - 0.50).abs().idxmin()]

    test_metrics_default = compute_binary_metrics(y_test, best_test_probs, threshold=0.50)
    test_metrics_optimal = compute_binary_metrics(
        y_test, best_test_probs, threshold=optimal_threshold
    )

    abs_savings = int(test_metrics_default["total_cost"] - test_metrics_optimal["total_cost"])
    pct_savings = (
        round(abs_savings / test_metrics_default["total_cost"] * 100, 2)
        if test_metrics_default["total_cost"] > 0
        else 0.0
    )
    savings_per_10k = round(abs_savings / len(y_test) * 10_000, 2)

    # Tier breakdown on test set
    actions = pd.Series(
        [assign_action(p, optimal_threshold) for p in best_test_probs],
        index=y_test.index,
        name="action",
    )
    tier_distribution = {}
    for tier in ["APPROVE", "REVIEW", "BLOCK"]:
        mask = actions == tier
        cnt = int(mask.sum())
        fraud_cnt = int(y_test[mask].sum()) if cnt > 0 else 0
        tier_distribution[tier] = {
            "count": cnt,
            "pct_of_txns": round(cnt / len(y_test) * 100, 2),
            "fraud_count": fraud_cnt,
            "fraud_rate_pct": round((fraud_cnt / cnt * 100) if cnt > 0 else 0.0, 2),
        }

    print(f"      Optimal threshold (OOF train): {optimal_threshold:.2f} "
          f"(OOF cost: ${int(oof_opt_row['total_cost']):,} vs. ${int(oof_def_row['total_cost']):,} at 0.50)")
    print(f"      Test @ 0.50 -> Precision={test_metrics_default['precision']:.4f}, "
          f"Recall={test_metrics_default['recall']:.4f}, Cost=${test_metrics_default['total_cost']:,}")
    print(f"      Test @ {optimal_threshold:.2f} -> Precision={test_metrics_optimal['precision']:.4f}, "
          f"Recall={test_metrics_optimal['recall']:.4f}, Cost=${test_metrics_optimal['total_cost']:,}")
    print(f"      Test Cost Savings: ${abs_savings:,} ({pct_savings:.1f}% reduction | "
          f"${savings_per_10k:,.0f} per 10,000 txns)")

    # 6. Generate Charts & Save Artifacts
    print("\n[6/6] Saving Figures, Model Pipeline, and Metadata...")
    imp_df = extract_feature_importances(best_pipeline, top_n=15)

    plot_cost_vs_threshold(cost_curve_df, optimal_threshold, FIGURES_DIR / "cost_vs_threshold.png")
    plot_feature_importances(imp_df, best_model_name, FIGURES_DIR / "feature_importances.png")
    plot_model_comparison(results_df, best_model_name, FIGURES_DIR / "model_comparison.png")
    plot_pr_roc_curves(
        y_test, test_scores_map, best_model_name, optimal_threshold, FIGURES_DIR / "pr_roc_curves.png"
    )

    model_path = MODELS_DIR / "fraud_model.joblib"
    joblib.dump(best_pipeline, model_path)

    # Save baseline reference medians (for local perturbation explanations in app.py)
    baseline_row = {}
    for col in num_cols:
        baseline_row[col] = round(float(X_train[col].median()), 4)
    for col in CAT_COLS:
        baseline_row[col] = str(X_train[col].mode().iloc[0])

    # Numeric ranges for sensible input bounds in app.py
    numeric_stats = {}
    for col in raw_cols:
        if col in num_cols:
            numeric_stats[col] = {
                "min": round(float(df[col].min()), 2),
                "median": round(float(df[col].median()), 2),
                "max": round(float(df[col].max()), 2),
                "p95": round(float(df[col].quantile(0.95)), 2),
            }

    metadata = {
        "best_model_name": best_model_name,
        "best_rf_tuned_params": best_rf_params,
        "seed": SEED,
        "cost_fn": COST_FN,
        "cost_fp": COST_FP,
        "optimal_threshold": optimal_threshold,
        "block_threshold": BLOCK_THRESHOLD,
        "cat_cols": CAT_COLS,
        "num_cols": num_cols,
        "raw_cols": raw_cols,
        "categorical_options": {
            col: sorted(df[col].unique().tolist()) for col in CAT_COLS
        },
        "imputation_medians": cleaning_summary["imputation_medians"],
        "baseline_row": baseline_row,
        "numeric_stats": numeric_stats,
        "cleaning_summary": cleaning_summary,
        "split_summary": {
            "test_size": TEST_SIZE,
            "n_splits": N_SPLITS,
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "fraud_train": int(y_train.sum()),
            "fraud_test": int(y_test.sum()),
            "fraud_rate": round(float(y.mean()), 6),
        },
        "oof_threshold_summary": {
            "optimal_threshold": optimal_threshold,
            "oof_optimal_cost": int(oof_opt_row["total_cost"]),
            "oof_default_cost": int(oof_def_row["total_cost"]),
            "oof_savings": int(oof_def_row["total_cost"] - oof_opt_row["total_cost"]),
        },
        "test_metrics_default": test_metrics_default,
        "test_metrics_optimal": test_metrics_optimal,
        "cost_savings": {
            "default_cost": test_metrics_default["total_cost"],
            "optimal_cost": test_metrics_optimal["total_cost"],
            "absolute_savings": abs_savings,
            "percent_reduction": pct_savings,
            "savings_per_10k": savings_per_10k,
        },
        "tier_distribution_test": tier_distribution,
        "model_comparison": results_df.sort_values("cv_pr_auc", ascending=False).to_dict(
            orient="records"
        ),
        "top_features": [
            {
                "raw_feature": str(r["raw_feature"]),
                "feature": str(r["feature"]),
                "importance": round(float(r["importance"]), 6),
            }
            for _, r in imp_df.iterrows()
        ],
    }

    meta_path = MODELS_DIR / "model_meta.json"
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"      Saved model:    {model_path}")
    print(f"      Saved metadata: {meta_path}")
    print(f"      Saved figures:  {FIGURES_DIR} ({len(list(FIGURES_DIR.glob('*.png')))} PNGs)")
    print("=" * 72)


if __name__ == "__main__":
    main()
