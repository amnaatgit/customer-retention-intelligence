# 🎯 Customer Retention Intelligence — Telco Churn

A **full-scale, end-to-end data science project** that answers the questions every
subscription business asks: **who is leaving, why, when, and what should we do about it** —
with statistical evidence behind every claim.

Built on the IBM Telco Customer Churn dataset (7,043 customers, 21 features).

## Pipeline

| Stage | Techniques |
|-------|-----------|
| **EDA** | Churn distribution across contract, tenure, services, payment, revenue impact |
| **Statistical Testing** | Chi-square tests + Cramér's V effect size + t-tests to *prove* drivers |
| **Segmentation** | RFM feature engineering → K-Means (elbow + silhouette) → 4 named segments |
| **Survival Analysis** | Kaplan-Meier curves, hazard-rate analysis, Cox Proportional Hazards model |
| **Prediction** | Logistic Regression / Random Forest / XGBoost, **all three tuned via GridSearchCV**; imbalance handling empirically compared (class weighting vs SMOTE) |
| **Evaluation** | ROC-AUC, PR-AUC, calibration curve, confusion matrix |
| **Threshold Optimization** | Profit-maximizing decision cutoff (not arbitrary 0.5) |
| **Explainability** | SHAP global summary, importance, dependence plots |
| **Strategy** | Action matrix (risk × value), cumulative gains & lift, ROI simulation |

## Headline results
- **Logistic Regression, Random Forest, and XGBoost are all tuned via `GridSearchCV`** (not just the winner) — a fair fight, and XGBoost wins it narrowly: PR-AUC 0.648 vs Random Forest's 0.647 and Logistic Regression's 0.637
- **Champion model** — ROC-AUC ≈ 0.84, PR-AUC ≈ 0.65
- **5-fold CV** confirms this isn't a lucky split: ROC-AUC 0.845 ± 0.011, PR-AUC 0.659 ± 0.020
- **Imbalance handling, empirically justified**: `scale_pos_weight` beats SMOTE oversampling head-to-head across the same 5 folds (PR-AUC 0.659 vs 0.646) — see `scripts/build_robustness.py`
- **Cox model** concordance ≈ 0.81 — strong time-to-churn prediction
- Top drivers (chi-square + SHAP): contract type, tenure, fiber-optic internet, tech support, payment method
- Targeting the top ~20% highest-risk customers captures **~49% of all churners**
- A profit-optimized retention campaign (decision threshold 0.44) returns an estimated **~282% ROI**

## Interactive dashboard (6 pages)
`app/streamlit_app.py` — Executive Summary · Churn Analysis · Segmentation ·
Model Performance · **Customer Explorer with what-if simulator** · Retention Planner

## Scoring API
`app/api.py` — a FastAPI service so the model can be called programmatically, not just
viewed in a dashboard. Accepts raw customer attributes, applies the same feature
engineering used in training, and returns churn probability, risk/value band, and the
recommended retention action.
```bash
uvicorn app.api:app --reload --port 8000
# interactive docs: http://localhost:8000/docs
```

## Project structure
```
retention/
├── data/          # raw + cleaned + segmented + scored datasets
├── notebooks/
│   └── retention_analysis.ipynb   # full narrated analysis (executed, all figures embedded)
├── models/        # tuned model + scaler + features + optimal threshold + saved test split
├── app/
│   ├── streamlit_app.py           # 6-page interactive dashboard
│   └── api.py                     # FastAPI scoring service
├── tests/         # pytest: data integrity, model behavior, API contract
├── outputs/       # 19 exported figures + CV/SMOTE robustness results
├── scripts/       # reproducible build scripts for each stage
├── .github/workflows/ci.yml       # runs the test suite on every push/PR
├── requirements.txt        # exact pinned versions (reproducible installs)
├── requirements-dev.txt    # + pytest/httpx for running tests
└── README.md
```

## Run it
```bash
pip install -r requirements.txt

# explore the analysis — open in VS Code / Jupyter:
notebooks/retention_analysis.ipynb   (already executed; or Run All)

# launch the dashboard:
streamlit run app/streamlit_app.py

# or launch the scoring API:
uvicorn app.api:app --reload --port 8000
```

## Test it
```bash
pip install -r requirements-dev.txt
pytest -v
```

## Deploy the dashboard (free)
Push to GitHub → deploy on **Streamlit Community Cloud** (share.streamlit.io),
main file `app/streamlit_app.py`. The notebook renders directly on GitHub.

## Tech
pandas · scikit-learn · XGBoost · SHAP · lifelines · imbalanced-learn · Streamlit · FastAPI · Plotly · SciPy · pytest
