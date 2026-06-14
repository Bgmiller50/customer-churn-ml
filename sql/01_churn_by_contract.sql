-- Churn rate and revenue exposure by contract type
SELECT
    Contract,
    COUNT(*) AS customers,
    ROUND(100.0 * AVG(churn), 2) AS churn_rate_pct,
    ROUND(AVG(MonthlyCharges), 2) AS avg_monthly_charges,
    ROUND(SUM(MonthlyCharges * churn), 2) AS monthly_revenue_lost
FROM customers
GROUP BY Contract
ORDER BY churn_rate_pct DESC;
