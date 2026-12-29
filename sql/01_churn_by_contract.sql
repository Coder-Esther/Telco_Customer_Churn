-- Which contract types lose the most customers?
WITH contract_summary AS (
    SELECT
        contract,
        COUNT(*) AS customers,
        SUM(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) AS churned
    FROM customers
    GROUP BY contract
)
SELECT
    contract,
    customers,
    churned,
    -- 100.0 (not 100) avoids integer division, which would drop the decimals.
    ROUND(100.0 * churned / customers, 1) AS churn_rate_pct,
    -- SUM() OVER () is the total across all rows, without collapsing them.
    ROUND(100.0 * churned / SUM(churned) OVER (), 1) AS share_of_churners_pct
FROM contract_summary
ORDER BY churn_rate_pct DESC;
