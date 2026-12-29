-- At what tenure do we see the most churned customers?
WITH banded AS (
    SELECT
        CASE
            WHEN tenure <= 6 THEN '00-06 months'
            WHEN tenure <= 12 THEN '07-12 months'
            WHEN tenure <= 24 THEN '13-24 months'
            WHEN tenure <= 48 THEN '25-48 months'
            ELSE '49-72 months'
        END AS tenure_band,
        CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END AS churned
    FROM customers
),
band_summary AS (
    SELECT tenure_band, COUNT(*) AS customers, SUM(churned) AS churned
    FROM banded
    GROUP BY tenure_band
)
SELECT
    tenure_band,
    customers,
    churned,
    ROUND(100.0 * churned / customers, 1) AS churn_rate_pct,
    -- ORDER BY inside OVER makes this a running total.
    ROUND(
        100.0 * SUM(churned) OVER (ORDER BY tenure_band) / SUM(churned) OVER (), 1
    ) AS running_share_of_churners_pct
FROM band_summary
ORDER BY tenure_band;
