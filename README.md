# Fraud Detection System

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://krisha-fraud-detection.streamlit.app)

A production-style, end-to-end **cost-sensitive fraud detection pipeline and live risk scoring dashboard** built in pure Python with scikit-learn and Streamlit.

> Built to solve real-world imbalanced classification (**1.66% fraud rate**), prevent data leakage across every fold, and optimize decisions directly for **expected business cost** instead of misleading raw accuracy.

---

## Business Problem

Payment fraud is rare (~1 in 60 transactions here) yet financially asymmetric:
- **Missed Fraud (False Negative):** `$200` average loss per transaction
- **Manual Review (False Positive):** `$5` operational cost per flagged transaction

Using a naive `0.50` probability threshold ignores this 40:1 cost asymmetry and leaves substantial fraud undetected. This system ranks transactions by calibrated risk, optimizes the decision threshold strictly on **out-of-fold training probabilities**, and operationalizes a 3-tier action policy:

| Action Tier | Risk Score Rule | Operational Action |
| :--- | :--- | :--- |
| **APPROVE** | `< 28.0%` | Approve immediately (zero customer friction) |
| **REVIEW** | `28.0% – 59.9%` | Route to manual fraud analyst (`$5` review vs. `$200` fraud risk) |
| **BLOCK** | `≥ 60.0%` | Decline automatically and alert cardholder |

---

## Key Results

All models were trained on a **19,986-row cleaned dataset** (`60` exact duplicates and `14` impossible rows removed) using a stratified 75/25 split (`14,989` train / `4,997` holdout test) and evaluated via **5-fold stratified cross-validation scored with PR-AUC (`average_precision`)**.

| Model | 5-Fold CV PR-AUC | Test PR-AUC | Test ROC-AUC | Accuracy | Precision | Recall | Cost @ 0.50 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **★ Random Forest (Tuned)** | **0.5017 ± 0.0238** | **0.4958** | **0.9014** | 0.9632 | 0.2437 | 0.5783 | $7,745 |
| Random Forest (Baseline) | 0.4561 ± 0.0430 | 0.4652 | 0.8987 | 0.9456 | 0.1684 | 0.5783 | $8,185 |
| Gradient Boosting | 0.4362 ± 0.0654 | 0.4328 | 0.8847 | 0.9876 | 0.7143 | 0.4217 | $9,670 |
| Logistic Regression (Plain) | 0.3036 ± 0.0405 | 0.2768 | 0.8863 | 0.9844 | 0.6667 | 0.1205 | $14,625 |
| Logistic Regression (Balanced) | 0.2637 ± 0.0578 | 0.1841 | 0.8879 | 0.8469 | 0.0811 | 0.7952 | $7,140 |
| Logistic Regression (Oversampled) | 0.2615 ± 0.0565 | 0.1864 | 0.8867 | 0.8475 | 0.0803 | 0.7831 | $7,320 |
| Isolation Forest (Unsupervised) | 0.1240 ± 0.0324 | 0.0662 | 0.7841 | 0.9688 | 0.0899 | 0.0964 | $15,405 |

- **Selected Model:** `Random Forest (Tuned)` via `GridSearchCV` (`max_depth=14`, `min_samples_leaf=20`, `n_estimators=200`, `class_weight="balanced_subsample"`).
- **Signal Lift:** Test PR-AUC of **0.4958** is **~30× higher** than the `0.0166` no-skill baseline.
- **Top Feature Driver:** The engineered feature **`amount_ratio` (`amount_usd / avg_amount_30d`)** accounts for **26.0%** of total model importance, ahead of `amount_usd` (`16.2%`), `hour` (`9.1%`), `distance_from_home_km` (`6.0%`), `merchant_category: Luxury` (`5.8%`), and `ip_risk_score` (`5.3%`).

---

## Business Cost Impact

Optimizing the decision threshold on **out-of-fold training predictions** (`cross_val_predict`) shifts the threshold from `0.50` → **`0.28`** — never touching the holdout test set during tuning.

| Evaluation Set | Threshold | Recall | Missed Fraud (FN) | Manual Reviews (FP) | Total Cost | Savings |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Training (OOF) | `0.50` | — | — | — | `$21,455` | — |
| Training (OOF) | **`0.28`** | — | — | — | **`$16,620`** | **`$4,835` (22.5%)** |
| Holdout Test | `0.50` | `57.83%` | `35` | `149` | `$7,745` | — |
| Holdout Test | **`0.28`** | **`73.49%`** | **`22`** | **`495`** | **`$6,875`** | **`$870` (11.2%)** |

- Extrapolated savings: **`$1,741` saved per 10,000 transactions** vs. the default `0.50` threshold.

### 3-Tier Policy Breakdown (Holdout Test Set, `n = 4,997`)

| Action Tier | Transactions | Volume Share | Actual Fraud | Observed Fraud Rate |
| :--- | :---: | :---: | :---: | :---: |
| **APPROVE** (`< 28%`) | 4,441 | 88.87% | 22 | 0.50% |
| **REVIEW** (`28%–59.9%`) | 450 | 9.01% | 18 | 4.00% |
| **BLOCK** (`≥ 60%`) | 106 | 2.12% | 43 | **40.57%** |

---

## Key Technical Practices

- **Strict Reproducibility:** `SEED = 42` applied across splits, cross-validation, resampling, and estimators.
- **Zero Data Leakage:** Fresh `ColumnTransformer` (`StandardScaler` + `OneHotEncoder(handle_unknown="ignore")`) wrapped inside a scikit-learn `Pipeline` for every model; minority oversampling (`sklearn.utils.resample`) and `IsolationForest` fit strictly inside each training fold.
- **Threshold Hygiene:** Probability threshold tuned exclusively on out-of-fold training predictions via `cross_val_predict`, evaluated once on the untouched test split.
- **Model-Faithful Local Explanations:** The Streamlit scorer computes single-feature perturbation impacts against the typical training baseline to show exactly which features push a transaction's risk up or down.

---

## Project Structure

```text
fraud-detection-system/
├── data/
│   └── transactions_project.csv      # Raw transaction dataset (20,060 rows)
├── models/
│   ├── fraud_model.joblib            # Best fitted scikit-learn Pipeline
│   └── model_meta.json               # Thresholds, schema, metrics, and metadata
├── reports/
│   └── figures/
│       ├── class_imbalance.png
│       ├── fraud_rate_category_hour.png
│       ├── cost_vs_threshold.png
│       ├── feature_importances.png
│       ├── model_comparison.png
│       └── pr_roc_curves.png
├── train.py                          # End-to-end training & evaluation pipeline
├── app.py                            # Interactive Streamlit risk scoring dashboard
├── notebook.ipynb                    # Clean EDA & modeling walkthrough notebook
├── requirements.txt                  # Pinned minimal Python dependencies
└── README.md                         # Project documentation
```

---

## Dashboard Preview & Charts

| Cost vs. Threshold Optimization | Top Fraud Risk Drivers |
| :---: | :---: |
| ![Cost vs Threshold](reports/figures/cost_vs_threshold.png) | ![Feature Importances](reports/figures/feature_importances.png) |

| Model Benchmark | Fraud Rate by Category & Hour |
| :---: | :---: |
| ![Model Comparison](reports/figures/model_comparison.png) | ![Fraud Rate by Category and Hour](reports/figures/fraud_rate_category_hour.png) |

> **Note:** Add live Streamlit app screenshots here (e.g., `reports/screenshots/live_scorer.png` and `reports/screenshots/performance_tab.png`) after capturing your local run.

---

## Tech Stack

- **Core ML & Data:** Python 3.11, `pandas`, `numpy`, `scikit-learn`, `joblib`
- **Visualization:** `matplotlib`, `seaborn`
- **Web App:** `streamlit`
- **No external resampling or JS dependencies:** 100% pure Python stack (no `imbalanced-learn`, no Node.js)

---

## Run Locally

```bash
# 1. Install pinned dependencies
pip install -r requirements.txt

# 2. Train models, optimize threshold, and generate artifacts & charts
python train.py

# 3. Launch the interactive Streamlit risk scoring dashboard
streamlit run app.py
```

---

## Author

**Krisha Desai** — [github.com/krishadesai16](https://github.com/krishadesai16)
