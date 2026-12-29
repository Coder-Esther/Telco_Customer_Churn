-- Who are the three highest-paying current month-to-month customers
-- for each internet service? (A simple list, before we have a model.)
WITH ranked AS (
    SELECT
        internet_service,
        customer_id,
        tenure,
        monthly_charges,
        ROW_NUMBER() OVER (
            PARTITION BY internet_service
            ORDER BY monthly_charges DESC, customer_id
        ) AS position
    FROM customers
    WHERE churn = 'No' AND contract = 'Month-to-month'
)
SELECT internet_service, position, customer_id, tenure, monthly_charges
FROM ranked
-- A window function cannot be used in WHERE directly, so we filter here instead.
WHERE position <= 3
ORDER BY internet_service, position;
