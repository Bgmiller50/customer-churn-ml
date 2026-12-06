# Project Report: Customer Churn Prediction

**Author:** Barrington Miller  
**Repository:** [github.com/Bgmiller50/customer-churn-ml](https://github.com/Bgmiller50/customer-churn-ml)

---

## 1. Executive Summary

This project predicts telecom customer churn using 7,043 customer records. The workflow combines SQL segment analytics, exploratory analysis, supervised classification, and **SHAP-based interpretability** for retention strategy.

**Key result:** Logistic Regression achieved **ROC-AUC 0.841** (CV 0.845) with SHAP-interpretable drivers: tenure, contract type, and monthly charges.

---

## 2. Business Context

### Problem
Churn directly impacts recurring revenue. Proactive retention campaigns need:
1. Risk scoring at the customer level
2. Segment-level understanding of churn drivers
3. Interpretable features for CRM action

### Success criteria
| Criterion | Target | Outcome |
|-----------|--------|---------|
| Discrimination (ROC-AUC) | > 0.80 | ✅ 0.841 test (CV 0.845) |
| Segment SQL analytics | 3+ queries | ✅ 3 queries |
| Interpretability | SHAP + importance | ✅ Both |
| Reproducibility | `make pipeline` | ✅ |

---

## 3. Data

| Item | Detail |
|------|--------|
| Source | IBM Telco Customer Churn |
| Customers | 7,043 |
| Churn rate | ~26% |
| Features | 19 (4 numeric + 15 categorical) |

---

## 4. Methodology

```
Download CSV → clean → EDA → SQL (DuckDB) → train/test split
    → Logistic Regression vs Random Forest (5-fold CV)
    → evaluation → SHAP + feature importance
```

---

## 5. SQL Insights

| Query | Finding |
|-------|---------|
| Churn by contract | Month-to-month contracts have highest churn |
| Churn by tenure | Newer customers churn at higher rates |
| Churn by payment | Electronic check users churn more |

---

## 6. Model Results

| Model | Test ROC-AUC | 5-Fold CV |
|-------|--------------|-----------|
| Logistic Regression | **0.841** | **0.845** |
| Random Forest | 0.821 | 0.825 |

### Top drivers
1. Contract type (month-to-month)
2. Tenure (months)
3. Monthly charges
4. Internet service type
5. Total charges

---

## 7. Recommendations

1. **Target month-to-month customers** under 12 months tenure for retention offers.
2. **Bundle incentives** for fiber customers with high monthly charges.
3. **Use SHAP scores** to personalize outreach — not just risk rank.
4. **Tune threshold** to match retention campaign capacity (precision vs. recall).

---

## 8. Limitations

- Single telecom snapshot — no time-series or causal inference
- Synthetic/demo dataset from IBM — not a live production system
- Churn definition is binary monthly exit — no revenue LTV modeling

---

## 9. Reproducibility

```bash
make setup && make pipeline && make test
```

**Barrington Miller** — [GitHub](https://github.com/Bgmiller50) · barringtonmiller55@gmail.com
