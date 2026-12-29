-- Which combinations of contract and internet service have the highest churn?
WITH group_summary AS (
    SELECT
        contract,
        internet_service,
        COUNT(*) AS customers,
        SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) AS churned
    FROM customers
    GROUP BY contract, internet_service
),
rates AS (
    SELECT
        *,
        100.0 * churned / customers AS churn_rate,
        100.0 * SUM(churned) OVER () / SUM(customers) OVER () AS overall_rate
    FROM group_summary
)
SELECT
    RANK() OVER (ORDER BY churn_rate DESC) AS churn_rank,
    contract,
    internet_service,
    customers,
    ROUND(churn_rate, 1) AS churn_rate_pct,
    ROUND(churn_rate - overall_rate, 1) AS points_vs_average
FROM rates
ORDER BY churn_rank;
