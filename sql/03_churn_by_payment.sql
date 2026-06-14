-- Payment method and billing preferences vs churn
SELECT
    PaymentMethod,
    PaperlessBilling,
    COUNT(*) AS customers,
    ROUND(100.0 * AVG(churn), 2) AS churn_rate_pct,
    ROUND(AVG(tenure), 1) AS avg_tenure_months
FROM customers
GROUP BY PaymentMethod, PaperlessBilling
HAVING COUNT(*) >= 200
ORDER BY churn_rate_pct DESC;
