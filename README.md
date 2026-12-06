# Customer Churn Prediction

[![CI](https://github.com/Bgmiller50/customer-churn-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/Bgmiller50/customer-churn-ml/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E)](https://scikit-learn.org/)
[![SHAP](https://img.shields.io/badge/SHAP-interpretability-purple)](https://shap.readthedocs.io/)

> End-to-end churn analytics: SQL segment analysis → ML classification → SHAP interpretability for retention strategy.

**Author:** [Barrington Miller](https://github.com/Bgmiller50) — M.S. Data Science

---

## Pipeline overview

| Stage | Module | Output |
|-------|--------|--------|
| 1. Data ingestion | `src/load_data.py` | 7,043 cleaned customer records |
| 2. EDA | `src/eda.py` | Churn patterns + 5 figures |
| 3. SQL analytics | `src/analytics.py` | Segment metrics via DuckDB |
| 4. Training | `src/train.py` | LR vs RF with 5-fold CV |
| 5. Evaluation | `src/evaluate.py` | ROC, calibration, business metrics |
| 6. Interpretation | `src/interpret.py` | **SHAP** + feature importance |
| 7. Orchestration | `src/run_pipeline.py` | One-command run |

---

## Results

| Metric | Value |
|--------|-------|
| Customers | **7,043** |
| Churn rate | **~26%** |
| Best model | Logistic Regression |
| Test ROC-AUC | **0.841** |
| 5-fold CV ROC-AUC | **0.845** |

<p align="center">
  <img src="reports/figures/roc_curve.png" width="32%" alt="ROC curve" />
  <img src="reports/figures/churn_by_contract.png" width="32%" alt="Churn by contract" />
  <img src="reports/figures/shap_summary.png" width="32%" alt="SHAP summary" />
</p>

<p align="center">
  <img src="reports/figures/tenure_by_churn.png" width="48%" alt="Tenure by churn" />
  <img src="reports/figures/threshold_sensitivity.png" width="48%" alt="Threshold sensitivity" />
</p>

📄 [reports/PROJECT_REPORT.md](reports/PROJECT_REPORT.md) · 📓 [notebooks/01_end_to_end_analysis.ipynb](notebooks/01_end_to_end_analysis.ipynb)

---

## Quick start

```bash
git clone https://github.com/Bgmiller50/customer-churn-ml.git
cd customer-churn-ml
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
make pipeline
make test
```

Tests run automatically on every push and pull request via [GitHub Actions](.github/workflows/ci.yml).

---

## Why this project

- **Product analytics** — churn prediction maps directly to SaaS and marketplace data science work
- **SHAP interpretability** — explains *why* a customer is at risk
- **SQL + ML** — DuckDB segment analytics feed the same pipeline as the model
- **Business framing** — retention recommendations, not just model metrics

---

## More projects

| Project | Focus |
|---------|-------|
| [heart-disease-ml](https://github.com/Bgmiller50/heart-disease-ml) | Clinical ML · small cohort |
| [hospital-readmission-ml](https://github.com/Bgmiller50/hospital-readmission-ml) | Healthcare ops · 101K rows · SQL |
| [bike-demand-forecasting](https://github.com/Bgmiller50/bike-demand-forecasting) | Daily demand forecasting with chronological validation (test R² 0.717) |

---

## Contact

**Barrington Miller** — Austin, TX · barringtonmiller55@gmail.com · [GitHub](https://github.com/Bgmiller50)
