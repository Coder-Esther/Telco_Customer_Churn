-- Do higher-paying customers churn more, and how much revenue do they represent?
WITH spending_groups AS (
    SELECT
        monthly_charges,
        CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END AS churned,
        -- NTILE(5) makes five equal-sized groups. customer_id settles ties.
        NTILE(5) OVER (ORDER BY monthly_charges, customer_id) AS spending_group
    FROM customers
),
group_summary AS (
    SELECT
        spending_group,
        COUNT(*) AS customers,
        MIN(monthly_charges) AS lowest_charge,
        MAX(monthly_charges) AS highest_charge,
        100.0 * AVG(churned) AS churn_rate,
        SUM(churned * monthly_charges) AS revenue_lost
    FROM spending_groups
    GROUP BY spending_group
)
SELECT
    spending_group,
    customers,
    lowest_charge,
    highest_charge,
    ROUND(churn_rate, 1) AS churn_rate_pct,
    ROUND(revenue_lost, 2) AS revenue_lost,
    ROUND(100.0 * revenue_lost / SUM(revenue_lost) OVER (), 1) AS share_of_all_lost_pct
FROM group_summary
ORDER BY spending_group;
