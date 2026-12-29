-- Within each contract type, which payment method has the highest churn?
WITH payment_summary AS (
    SELECT
        contract,
        payment_method,
        COUNT(*) AS customers,
        100.0 * AVG(CASE WHEN churn = 'Yes' THEN 1 ELSE 0 END) AS churn_rate
    FROM customers
    GROUP BY contract, payment_method
)
SELECT
    contract,
    -- PARTITION BY restarts the ranking for each contract type.
    RANK() OVER (PARTITION BY contract ORDER BY churn_rate DESC) AS rank_in_contract,
    payment_method,
    customers,
    ROUND(churn_rate, 1) AS churn_rate_pct
FROM payment_summary
ORDER BY contract, rank_in_contract;
