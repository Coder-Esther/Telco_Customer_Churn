-- Among internet customers, does churn differ by the number of add-on services?
WITH addon_counts AS (
    SELECT
        tenure,
        CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END AS churned,
        CASE WHEN contract = 'Month-to-month' THEN 1 ELSE 0 END AS is_monthly,
        -- In SQLite a true comparison equals 1, so adding them counts the add-ons.
        (online_security = 'Yes') + (online_backup = 'Yes')
            + (device_protection = 'Yes') + (tech_support = 'Yes')
            + (streaming_tv = 'Yes') + (streaming_movies = 'Yes') AS addons
    FROM customers
    WHERE internet_service <> 'No'
),
addon_summary AS (
    SELECT
        addons,
        COUNT(*) AS customers,
        100.0 * AVG(churned) AS churn_rate,
        AVG(tenure) AS avg_tenure,
        100.0 * AVG(is_monthly) AS monthly_contract_pct
    FROM addon_counts
    GROUP BY addons
)
SELECT
    addons,
    customers,
    ROUND(churn_rate, 1) AS churn_rate_pct,
    -- LAG looks at the previous row, here the group with one fewer add-on.
    ROUND(churn_rate - LAG(churn_rate) OVER (ORDER BY addons), 1)
        AS points_vs_one_fewer,
    -- These two columns show how else the groups differ.
    ROUND(avg_tenure, 1) AS avg_tenure_months,
    ROUND(monthly_contract_pct, 1) AS monthly_contract_pct
FROM addon_summary
ORDER BY addons;
