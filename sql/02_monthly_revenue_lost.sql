-- How much monthly revenue did churned customers represent, and where?
WITH revenue AS (
    SELECT
        contract,
        SUM(monthly_charges) AS monthly_revenue,
        SUM(CASE WHEN churn = 'Yes' THEN monthly_charges ELSE 0 END) AS revenue_lost
    FROM customers
    GROUP BY contract
)
SELECT
    contract,
    ROUND(monthly_revenue, 2) AS monthly_revenue,
    ROUND(revenue_lost, 2) AS revenue_lost,
    ROUND(100.0 * revenue_lost / monthly_revenue, 1) AS pct_of_contract_revenue,
    ROUND(100.0 * revenue_lost / SUM(revenue_lost) OVER (), 1) AS share_of_all_lost_pct,
    ROUND(SUM(revenue_lost) OVER (), 2) AS total_revenue_lost,
    ROUND(100.0 * SUM(revenue_lost) OVER () / SUM(monthly_revenue) OVER (), 1)
        AS total_lost_pct
FROM revenue
ORDER BY revenue_lost DESC;
