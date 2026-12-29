"""Interactive Streamlit dashboard for live transaction fraud risk scoring.

Run locally:
    streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
MODELS_DIR = Path("models")
MODEL_PATH = MODELS_DIR / "fraud_model.joblib"
META_PATH = MODELS_DIR / "model_meta.json"
FIGURES_DIR = Path("reports/figures")

DAY_LABELS = {
    0: "Mon (0)",
    1: "Tue (1)",
    2: "Wed (2)",
    3: "Thu (3)",
    4: "Fri (4)",
    5: "Sat (5)",
    6: "Sun (6)",
}

NAVY = "#1B2A4A"
TEAL = "#1B998B"
AMBER = "#D97706"
CORAL = "#E63946"
SLATE = "#64748B"

# Default realistic presets covering all 3 action tiers (calibrated post-training)
PRESETS: dict[str, dict[str, Any]] = {
    "low": {
        "hour": 14,
        "day_of_week": 2,
        "amount_usd": 32.50,
        "merchant_category": "Groceries",
        "payment_method": "Card",
        "device_type": "Mobile",
        "is_new_device": 0,
        "account_age_days": 820.0,
        "txns_last_24h": 1,
        "avg_amount_30d": 65.00,
        "failed_logins_24h": 0,
        "distance_from_home_km": 8.4,
        "is_international": 0,
        "country_mismatch": 0,
        "ip_risk_score": 14.0,
        "is_first_time_merchant": 0,
    },
    "medium": {
        "hour": 3,
        "day_of_week": 5,
        "amount_usd": 310.00,
        "merchant_category": "Electronics",
        "payment_method": "Card",
        "device_type": "Mobile",
        "is_new_device": 0,
        "account_age_days": 400.0,
        "txns_last_24h": 2,
        "avg_amount_30d": 95.00,
        "failed_logins_24h": 0,
        "distance_from_home_km": 40.0,
        "is_international": 0,
        "country_mismatch": 0,
        "ip_risk_score": 32.0,
        "is_first_time_merchant": 1,
    },
    "high": {
        "hour": 3,
        "day_of_week": 6,
        "amount_usd": 1450.00,
        "merchant_category": "Luxury",
        "payment_method": "Card",
        "device_type": "Desktop",
        "is_new_device": 1,
        "account_age_days": 14.0,
        "txns_last_24h": 5,
        "avg_amount_30d": 75.00,
        "failed_logins_24h": 2,
        "distance_from_home_km": 2450.0,
        "is_international": 1,
        "country_mismatch": 1,
        "ip_risk_score": 68.0,
        "is_first_time_merchant": 1,
    },
}

RAW_LABEL_MAP = {
    "hour": "Hour of Day",
    "day_of_week": "Day of Week",
    "amount_usd": "Amount (USD)",
    "merchant_category": "Merchant Category",
    "payment_method": "Payment Method",
    "device_type": "Device Type",
    "is_new_device": "New Device",
    "account_age_days": "Account Age (days)",
    "txns_last_24h": "Txns (Last 24h)",
    "avg_amount_30d": "30d Avg Amount (USD)",
    "failed_logins_24h": "Failed Logins (24h)",
    "distance_from_home_km": "Distance From Home (km)",
    "is_international": "International Txn",
    "country_mismatch": "Country Mismatch",
    "ip_risk_score": "IP Risk Score",
    "is_first_time_merchant": "First-Time Merchant",
    "amount_ratio": "Amount Ratio (Amt / 30d Avg)",
}


# ---------------------------------------------------------------------------
# Artifact Loading & Scoring Helpers
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_model(path: Path):
    return joblib.load(path)


@st.cache_data(show_spinner=False)
def load_metadata(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def assign_action(risk_pct: float, optimal_threshold: float, block_threshold: float) -> str:
    """Apply the three-tier decision rule."""
    if risk_pct >= block_threshold * 100.0:
        return "BLOCK"
    if risk_pct >= optimal_threshold * 100.0:
        return "REVIEW"
    return "APPROVE"


def compute_local_drivers(
    model,
    feature_row: pd.DataFrame,
    baseline_row: dict[str, Any],
    feature_order: list[str],
    top_k: int = 8,
) -> pd.DataFrame:
    """Compute exact single-feature perturbation impacts in percentage points.

    For each feature, replaces it with its typical training baseline value and
    measures delta = P(fraud | current) - P(fraud | baseline for feature i).
    Positive values push fraud risk UP; negative values pull fraud risk DOWN.
    """
    current_prob = float(model.predict_proba(feature_row[feature_order])[0, 1])

    rows_batch = []
    tested_cols = []
    for col in feature_order:
        perturbed = feature_row[feature_order].copy()
        perturbed.loc[perturbed.index[0], col] = baseline_row[col]
        rows_batch.append(perturbed)
        tested_cols.append(col)

    batch_df = pd.concat(rows_batch, axis=0, ignore_index=True)
    baseline_probs = model.predict_proba(batch_df)[:, 1]

    impacts = []
    for col, base_p in zip(tested_cols, baseline_probs):
        delta_pp = (current_prob - float(base_p)) * 100.0
        impacts.append(
            {
                "raw_col": col,
                "feature": RAW_LABEL_MAP.get(col, col),
                "value": feature_row[col].iloc[0],
                "baseline": baseline_row[col],
                "impact_pp": delta_pp,
                "abs_impact": abs(delta_pp),
            }
        )

    impact_df = (
        pd.DataFrame(impacts)
        .sort_values("abs_impact", ascending=False)
        .head(top_k)
        .sort_values("impact_pp", ascending=True)
        .reset_index(drop=True)
    )
    return impact_df


def plot_local_drivers(impact_df: pd.DataFrame) -> plt.Figure:
    """Render a crisp diverging horizontal bar chart of local risk drivers."""
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#F8FAFC")

    colors = [CORAL if v > 0 else TEAL for v in impact_df["impact_pp"]]
    bars = ax.barh(impact_df["feature"], impact_df["impact_pp"], color=colors, height=0.62, edgecolor="white")
    ax.axvline(0, color=NAVY, linewidth=1.1)

    max_abs = max(float(impact_df["abs_impact"].max()), 0.5)
    ax.set_xlim(-max_abs * 1.32, max_abs * 1.32)
    ax.set_xlabel("Impact on Fraud Risk (percentage points vs. typical transaction)", fontsize=9.5)
    ax.set_title("Top Local Drivers for This Transaction", fontsize=11.5, fontweight="bold", color=NAVY, pad=10)
    ax.grid(axis="x", color="#E2E8F0", linewidth=0.7)
    ax.grid(axis="y", visible=False)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")

    for bar, val in zip(bars, impact_df["impact_pp"]):
        offset = max_abs * 0.035
        x_pos = val + offset if val >= 0 else val - offset
        ha = "left" if val >= 0 else "right"
        ax.text(
            x_pos,
            bar.get_y() + bar.get_height() / 2,
            f"{val:+.2f} pp",
            va="center",
            ha=ha,
            fontsize=8.6,
            fontweight="bold",
            color=CORAL if val > 0 else TEAL,
        )

    plt.tight_layout()
    return fig


def apply_preset(preset_key: str) -> None:
    """Populate session state widget keys with a preset transaction."""
    for field, value in PRESETS[preset_key].items():
        st.session_state[f"inp_{field}"] = value


def init_input_state(default_key: str = "low") -> None:
    """Initialize widget defaults only once on first load."""
    for field, value in PRESETS[default_key].items():
        state_key = f"inp_{field}"
        if state_key not in st.session_state:
            st.session_state[state_key] = value


def inject_css() -> None:
    """Add clean, subtle portfolio styling."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.6rem;
            padding-bottom: 2.5rem;
            max-width: 1220px;
        }
        .hero-header {
            padding: 1.15rem 1.45rem;
            border-radius: 14px;
            background: linear-gradient(135deg, #1B2A4A 0%, #2B4570 100%);
            color: #FFFFFF;
            margin-bottom: 1.2rem;
            box-shadow: 0 4px 14px rgba(27, 42, 74, 0.14);
        }
        .hero-header h1 {
            margin: 0;
            font-size: 1.65rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #FFFFFF;
        }
        .hero-header p {
            margin: 0.3rem 0 0 0;
            font-size: 0.94rem;
            color: #CBD5E1;
        }
        .decision-card {
            border-radius: 14px;
            padding: 1.2rem 1.35rem;
            border: 1px solid #E2E8F0;
            background: #FFFFFF;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.05);
            margin-bottom: 0.85rem;
        }
        .risk-label {
            font-size: 0.78rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #64748B;
            margin-bottom: 0.25rem;
        }
        .risk-score {
            font-size: 2.55rem;
            font-weight: 800;
            line-height: 1.05;
            margin-bottom: 0.4rem;
        }
        .action-badge {
            display: inline-block;
            padding: 0.32rem 0.9rem;
            border-radius: 999px;
            font-weight: 800;
            font-size: 0.88rem;
            letter-spacing: 0.05em;
            color: #FFFFFF;
        }
        .risk-track {
            width: 100%;
            height: 12px;
            background: #E2E8F0;
            border-radius: 999px;
            overflow: hidden;
            margin: 0.65rem 0 0.4rem 0;
        }
        .risk-fill {
            height: 100%;
            border-radius: 999px;
            transition: width 0.25s ease;
        }
        .kpi-card {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.9rem 1rem;
        }
        .kpi-title {
            font-size: 0.76rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748B;
        }
        .kpi-val {
            font-size: 1.45rem;
            font-weight: 800;
            color: #1B2A4A;
            margin-top: 0.15rem;
        }
        .kpi-sub {
            font-size: 0.78rem;
            color: #64748B;
            margin-top: 0.1rem;
        }
        .small-muted {
            font-size: 0.82rem;
            color: #64748B;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Main App
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="Fraud Detection System | Risk Scoring Console",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_css()

    if not MODEL_PATH.exists() or not META_PATH.exists():
        st.error(
            "Trained model artifacts not found in `models/`. "
            "Please run `python train.py` first to train the model and generate charts."
        )
        st.stop()

    model = load_model(MODEL_PATH)
    meta = load_metadata(META_PATH)

    optimal_thr = float(meta["optimal_threshold"])
    block_thr = float(meta["block_threshold"])
    num_cols: list[str] = meta["num_cols"]
    cat_cols: list[str] = meta["cat_cols"]
    feature_order = num_cols + cat_cols
    cat_options: dict[str, list[str]] = meta["categorical_options"]
    baseline_row: dict[str, Any] = meta["baseline_row"]

    # Sidebar
    with st.sidebar:
        st.markdown("### 🛡️ System Summary")
        st.markdown(f"**Active Model:** `{meta['best_model_name']}`")
        st.markdown(
            f"**Training Set:** {meta['split_summary']['n_train']:,} txns "
            f"({meta['split_summary']['fraud_train']} fraud)"
        )
        st.markdown(
            f"**Holdout Test Set:** {meta['split_summary']['n_test']:,} txns "
            f"({meta['split_summary']['fraud_test']} fraud)"
        )
        st.markdown("---")
        st.markdown("### ⚖️ Cost-Based Policy")
        st.markdown(
            f"- **Missed Fraud (FN):** `${meta['cost_fn']}`\n"
            f"- **Manual Review (FP):** `${meta['cost_fp']}`\n"
            f"- **APPROVE:** `< {optimal_thr * 100:.1f}%`\n"
            f"- **REVIEW:** `{optimal_thr * 100:.1f}% – {block_thr * 100 - 0.1:.1f}%`\n"
            f"- **BLOCK:** `≥ {block_thr * 100:.1f}%`"
        )
        st.markdown("---")
        st.markdown(
            "**Author:** Krisha Desai  \n"
            "[GitHub Profile](https://github.com/krishadesai16)"
        )

    # Header Banner
    st.markdown(
        """
        <div class="hero-header">
            <h1>🛡️ Real-Time Transaction Fraud Detection System</h1>
            <p>Cost-sensitive scikit-learn pipeline • Out-of-fold threshold optimization • Live risk scoring &amp; feature attribution</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_scorer, tab_perf = st.tabs(
        ["🔍 Live Transaction Scorer", "📊 Model Performance & Business Impact"]
    )

    # =======================================================================
    # TAB 1: Live Transaction Scorer
    # =======================================================================
    with tab_scorer:
        init_input_state("low")

        st.markdown("#### Quick Example Presets")
        p1, p2, p3, p_spacer = st.columns([1.15, 1.25, 1.15, 2.45])
        with p1:
            st.button(
                "🟢 Low-Risk Example",
                on_click=apply_preset,
                args=("low",),
                width="stretch",
            )
        with p2:
            st.button(
                "🟡 Medium-Risk Example",
                on_click=apply_preset,
                args=("medium",),
                width="stretch",
            )
        with p3:
            st.button(
                "🔴 High-Risk Example",
                on_click=apply_preset,
                args=("high",),
                width="stretch",
            )

        st.markdown("---")

        # Grouped inputs for all 16 raw features
        col_a, col_b, col_c = st.columns(3, gap="medium")

        with col_a:
            st.markdown("##### 💳 Transaction Details")
            amount_usd = st.number_input(
                "Amount (USD)",
                min_value=0.01,
                max_value=25000.0,
                step=10.0,
                key="inp_amount_usd",
            )
            avg_amount_30d = st.number_input(
                "30-Day Avg Amount (USD)",
                min_value=0.01,
                max_value=10000.0,
                step=5.0,
                key="inp_avg_amount_30d",
            )
            merchant_category = st.selectbox(
                "Merchant Category",
                options=cat_options["merchant_category"],
                key="inp_merchant_category",
            )
            payment_method = st.selectbox(
                "Payment Method",
                options=cat_options["payment_method"],
                key="inp_payment_method",
            )
            hour = st.slider(
                "Hour of Day (0–23)",
                min_value=0,
                max_value=23,
                step=1,
                key="inp_hour",
            )
            day_of_week = st.selectbox(
                "Day of Week",
                options=list(DAY_LABELS.keys()),
                format_func=lambda d: DAY_LABELS[d],
                key="inp_day_of_week",
            )

        with col_b:
            st.markdown("##### 👤 Account & Behavior")
            account_age_days = st.number_input(
                "Account Age (days)",
                min_value=0.0,
                max_value=10000.0,
                step=10.0,
                key="inp_account_age_days",
            )
            txns_last_24h = st.slider(
                "Transactions in Last 24h",
                min_value=0,
                max_value=20,
                step=1,
                key="inp_txns_last_24h",
            )
            failed_logins_24h = st.slider(
                "Failed Logins (Last 24h)",
                min_value=0,
                max_value=10,
                step=1,
                key="inp_failed_logins_24h",
            )
            device_type = st.selectbox(
                "Device Type",
                options=cat_options["device_type"],
                key="inp_device_type",
            )
            is_new_device = st.selectbox(
                "New Device?",
                options=[0, 1],
                format_func=lambda x: "Yes (1)" if x == 1 else "No (0)",
                key="inp_is_new_device",
            )
            is_first_time_merchant = st.selectbox(
                "First-Time Merchant?",
                options=[0, 1],
                format_func=lambda x: "Yes (1)" if x == 1 else "No (0)",
                key="inp_is_first_time_merchant",
            )

        with col_c:
            st.markdown("##### 🌍 Location & Network Risk")
            distance_from_home_km = st.number_input(
                "Distance From Home (km)",
                min_value=0.0,
                max_value=30000.0,
                step=10.0,
                key="inp_distance_from_home_km",
            )
            ip_risk_score = st.slider(
                "IP Risk Score (0–100)",
                min_value=0.0,
                max_value=100.0,
                step=1.0,
                key="inp_ip_risk_score",
            )
            is_international = st.selectbox(
                "International Transaction?",
                options=[0, 1],
                format_func=lambda x: "Yes (1)" if x == 1 else "No (0)",
                key="inp_is_international",
            )
            country_mismatch = st.selectbox(
                "Country Mismatch?",
                options=[0, 1],
                format_func=lambda x: "Yes (1)" if x == 1 else "No (0)",
                key="inp_country_mismatch",
            )
            amount_ratio = float(amount_usd) / max(float(avg_amount_30d), 0.01)
            st.info(
                f"**Engineered Feature — `amount_ratio`:** `{amount_ratio:.2f}×` "
                f"(`amount_usd / avg_amount_30d`)"
            )

        # Build single-row DataFrame strictly matching pipeline schema
        txn_row = pd.DataFrame(
            [
                {
                    "hour": int(hour),
                    "day_of_week": int(day_of_week),
                    "amount_usd": float(amount_usd),
                    "merchant_category": str(merchant_category),
                    "payment_method": str(payment_method),
                    "device_type": str(device_type),
                    "is_new_device": int(is_new_device),
                    "account_age_days": float(account_age_days),
                    "txns_last_24h": int(txns_last_24h),
                    "avg_amount_30d": float(avg_amount_30d),
                    "failed_logins_24h": int(failed_logins_24h),
                    "distance_from_home_km": float(distance_from_home_km),
                    "is_international": int(is_international),
                    "country_mismatch": int(country_mismatch),
                    "ip_risk_score": float(ip_risk_score),
                    "is_first_time_merchant": int(is_first_time_merchant),
                    "amount_ratio": amount_ratio,
                }
            ]
        )[feature_order]

        prob = float(model.predict_proba(txn_row)[0, 1])
        risk_pct = prob * 100.0
        action = assign_action(risk_pct, optimal_thr, block_thr)

        if action == "BLOCK":
            badge_color = CORAL
            action_desc = "High fraud probability — automatically decline and trigger customer alert."
        elif action == "REVIEW":
            badge_color = AMBER
            action_desc = (
                f"Elevated risk (≥ {optimal_thr * 100:.0f}% cost-optimal threshold) — "
                f"route to manual review (${meta['cost_fp']} review vs. ${meta['cost_fn']} fraud loss)."
            )
        else:
            badge_color = TEAL
            action_desc = "Low fraud risk — approve instantly with zero customer friction."

        st.markdown("---")
        res_left, res_right = st.columns([1.05, 1.55], gap="large")

        with res_left:
            st.markdown(
                f"""
                <div class="decision-card" style="border-left: 6px solid {badge_color};">
                    <div class="risk-label">Predicted Fraud Risk Score</div>
                    <div class="risk-score" style="color: {badge_color};">{risk_pct:.1f}%</div>
                    <span class="action-badge" style="background-color: {badge_color};">{action}</span>
                    <div class="risk-track">
                        <div class="risk-fill" style="width: {min(risk_pct, 100.0):.1f}%; background-color: {badge_color};"></div>
                    </div>
                    <div class="small-muted" style="display:flex; justify-content:space-between;">
                        <span>0%</span>
                        <span>Review ≥ {optimal_thr*100:.0f}%</span>
                        <span>Block ≥ {block_thr*100:.0f}%</span>
                        <span>100%</span>
                    </div>
                    <p style="margin-top:0.85rem; margin-bottom:0; font-size:0.92rem; color:#334155;">
                        {action_desc}
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            expected_fn_cost = prob * meta["cost_fn"]
            expected_fp_cost = (1.0 - prob) * meta["cost_fp"]
            c1, c2 = st.columns(2)
            c1.metric(
                "Expected Fraud Loss (if Approved)",
                f"${expected_fn_cost:,.2f}",
                help=f"P(fraud) × ${meta['cost_fn']}",
            )
            c2.metric(
                "Expected Review Overhead",
                f"${expected_fp_cost:,.2f}",
                help=f"P(legit) × ${meta['cost_fp']}",
            )

        with res_right:
            impact_df = compute_local_drivers(
                model, txn_row, baseline_row, feature_order, top_k=8
            )
            fig = plot_local_drivers(impact_df)
            st.pyplot(fig, width="stretch")
            plt.close(fig)

        with st.expander("Inspect Exact Feature Vector Sent to Pipeline"):
            st.dataframe(txn_row, width="stretch", hide_index=True)

    # =======================================================================
    # TAB 2: Model Performance & Business Impact
    # =======================================================================
    with tab_perf:
        m_def = meta["test_metrics_default"]
        m_opt = meta["test_metrics_optimal"]
        savings = meta["cost_savings"]

        # Top KPI row
        k1, k2, k3, k4, k5 = st.columns(5)
        kpis = [
            (k1, "Selected Best Model", meta["best_model_name"], "Chosen by CV PR-AUC"),
            (k2, "Test PR-AUC", f"{m_opt['pr_auc']:.4f}", f"vs. {meta['split_summary']['fraud_rate']:.4f} baseline"),
            (k3, "Test ROC-AUC", f"{m_opt['roc_auc']:.4f}", "Held-out 25% split"),
            (k4, "Optimal Threshold", f"{optimal_thr:.2f}", "Tuned on OOF train set"),
            (
                k5,
                "Test Cost Savings",
                f"${savings['absolute_savings']:,.0f}",
                f"{savings['percent_reduction']:.1f}% lower vs. 0.50",
            ),
        ]
        for col, title, val, sub in kpis:
            col.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-title">{title}</div>
                    <div class="kpi-val">{val}</div>
                    <div class="kpi-sub">{sub}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("---")
        st.markdown("### 💰 Business Cost Impact: Default vs. Cost-Optimal Threshold")
        col_cmp, col_tier = st.columns([1.25, 1.0], gap="large")

        with col_cmp:
            cmp_df = pd.DataFrame(
                [
                    {
                        "Policy": "Default (Threshold = 0.50)",
                        "Accuracy": f"{m_def['accuracy']:.4f}",
                        "Precision": f"{m_def['precision']:.4f}",
                        "Recall": f"{m_def['recall']:.4f}",
                        "Missed Fraud (FN)": m_def["fn"],
                        "Reviews (FP)": m_def["fp"],
                        "Total Cost (USD)": f"${m_def['total_cost']:,.0f}",
                    },
                    {
                        "Policy": f"Cost-Optimal (Threshold = {optimal_thr:.2f})",
                        "Accuracy": f"{m_opt['accuracy']:.4f}",
                        "Precision": f"{m_opt['precision']:.4f}",
                        "Recall": f"{m_opt['recall']:.4f}",
                        "Missed Fraud (FN)": m_opt["fn"],
                        "Reviews (FP)": m_opt["fp"],
                        "Total Cost (USD)": f"${m_opt['total_cost']:,.0f}",
                    },
                ]
            )
            st.dataframe(cmp_df, width="stretch", hide_index=True)
            st.success(
                f"Lowering the threshold from **0.50 → {optimal_thr:.2f}** cuts held-out test cost "
                f"from **\\${savings['default_cost']:,.0f}** to **\\${savings['optimal_cost']:,.0f}** — "
                f"saving **\\${savings['absolute_savings']:,.0f} ({savings['percent_reduction']:.1f}%)**, "
                f"or **\\${savings['savings_per_10k']:,.0f} per 10,000 transactions**."
            )

        with col_tier:
            tier_rows = []
            for tier_name, info in meta["tier_distribution_test"].items():
                tier_rows.append(
                    {
                        "Action Tier": tier_name,
                        "Test Txns": f"{info['count']:,}",
                        "Share (%)": f"{info['pct_of_txns']:.2f}%",
                        "Actual Fraud": info["fraud_count"],
                        "Fraud Rate (%)": f"{info['fraud_rate_pct']:.2f}%",
                    }
                )
            st.markdown("##### 3-Tier Operational Policy (Held-Out Test Set)")
            st.dataframe(pd.DataFrame(tier_rows), width="stretch", hide_index=True)

        st.markdown("---")
        st.markdown("### 🏆 Model Comparison Table")
        comp_df = pd.DataFrame(meta["model_comparison"]).copy()
        display_df = pd.DataFrame(
            {
                "Model": comp_df["model"].apply(
                    lambda n: f"★ {n}" if n == meta["best_model_name"] else n
                ),
                "Accuracy": comp_df["test_accuracy"].map(lambda v: f"{v:.4f}"),
                "Precision": comp_df["test_precision"].map(lambda v: f"{v:.4f}"),
                "Recall": comp_df["test_recall"].map(lambda v: f"{v:.4f}"),
                "CV PR-AUC": comp_df["cv_pr_auc"].map(lambda v: f"{v:.4f}"),
                "Test PR-AUC": comp_df["test_pr_auc"].map(lambda v: f"{v:.4f}"),
                "ROC-AUC": comp_df["test_roc_auc"].map(lambda v: f"{v:.4f}"),
                "Cost @ 0.50": comp_df["test_cost_at_050"].map(lambda v: f"${v:,.0f}"),
            }
        )
        st.dataframe(display_df, width="stretch", hide_index=True)
        st.caption(
            "All supervised models use a fresh ColumnTransformer inside a scikit-learn Pipeline. "
            "Oversampling (Logistic Regression) and Isolation Forest are fitted strictly within each training fold. "
            f"Tuned Random Forest best params: `{meta['best_rf_tuned_params']}`."
        )

        st.markdown("---")
        st.markdown("### 📈 Evaluation & Diagnostic Visualizations")

        chart_pairs = [
            (
                ("cost_vs_threshold.png", "Cost vs. Threshold Optimization Curve"),
                ("feature_importances.png", f"Top Fraud Risk Drivers — {meta['best_model_name']}"),
            ),
            (
                ("model_comparison.png", "Model Benchmark (PR-AUC vs. ROC-AUC)"),
                ("pr_roc_curves.png", "Test Precision-Recall & ROC Curves"),
            ),
            (
                ("fraud_rate_category_hour.png", "Fraud Rate by Category & Hour of Day"),
                ("class_imbalance.png", "Dataset Class Imbalance"),
            ),
        ]

        for (f1, c1), (f2, c2) in chart_pairs:
            p_left = FIGURES_DIR / f1
            p_right = FIGURES_DIR / f2
            col1, col2 = st.columns(2, gap="medium")
            with col1:
                if p_left.exists():
                    st.image(str(p_left), caption=c1, width="stretch")
                else:
                    st.warning(f"Missing figure: `{p_left}`")
            with col2:
                if p_right.exists():
                    st.image(str(p_right), caption=c2, width="stretch")
                else:
                    st.warning(f"Missing figure: `{p_right}`")


if __name__ == "__main__":
    main()
