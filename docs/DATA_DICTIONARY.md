# Data Dictionary — Telco Customer Churn

Source: [IBM Telco Customer Churn on ICP4D](https://github.com/IBM/telco-customer-churn-on-icp4d)

## Target

| Variable | Definition |
|----------|------------|
| `churn` | 1 if customer left in last month; 0 if retained |
| `churn_label` | Human-readable outcome |

## Numeric features

| Variable | Description |
|----------|-------------|
| `SeniorCitizen` | 1 if customer is 65+ |
| `tenure` | Months as a customer |
| `MonthlyCharges` | Current monthly bill ($) |
| `TotalCharges` | Lifetime charges ($); coerced from string |

## Categorical features

| Variable | Description |
|----------|-------------|
| `Contract` | Month-to-month, One year, Two year |
| `InternetService` | DSL, Fiber optic, No |
| `PaymentMethod` | Electronic check, mailed check, bank transfer, credit card |
| `PhoneService`, add-ons | Service subscription flags |
| `gender`, `Partner`, `Dependents` | Demographics |

## Dropped

| Variable | Reason |
|----------|--------|
| `customerID` | Identifier |
| `Churn` | Replaced by binary `churn` |

## Notes

- 7,043 customers in source dataset
- ~26% churn rate
- `TotalCharges` blank for new customers (tenure=0) — median imputed in pipeline
