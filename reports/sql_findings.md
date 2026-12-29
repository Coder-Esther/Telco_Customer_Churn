# SQL findings

Eight business questions answered with SQL. The queries are in `sql/`, and the full results are in `reports/sql_results/`.

These describe all 7,043 customers in the snapshot. They show which groups churned more, **not why**. The file does not state a currency, so we assume US dollars.

| Question | Answer | Query |
|---|---|---|
| Which contracts lose the most customers? | Month-to-month: 42.7% churned, compared with 11.3% on one-year and 2.8% on two-year contracts. They make up 88.6% of all churned customers | `01` |
| How much monthly revenue was lost? | Churned customers represented $139,130.85 a month, or 30.5% of all monthly charges. Month-to-month customers account for 86.9% of that | `02` |
| At what tenure do we see the most churn? | 52.9% of customers with 0-6 months of tenure churned, compared with 9.5% at 49-72 months. 55.5% of churned customers had 12 months or less | `03` |
| Which combination has the highest churn? | Month-to-month with fiber optic: 54.6% churned, 28.1 percentage points above average | `04` |
| Does churn differ by number of add-ons? | Yes, from 52.2% with none to 5.3% with all six (internet customers only) | `05` |
| Which payment method has the highest churn? | Electronic check, within every contract type. For month-to-month customers it is 53.7% | `06` |
| Do higher-paying customers churn more? | Mostly. Churn is 9.2% in the lowest-paying fifth and peaks at 36.1% in the second-highest fifth. The top two fifths hold 65.0% of lost revenue | `07` |
| Who are the highest-paying current month-to-month customers? | See the results file. This ranks by spending only, not by risk | `08` |

## Read these with care

- **"Revenue lost" is one month of charges** for customers who have churned. It is not a yearly figure or a trend.
- **Groups differ in more than one way.** Internet customers with no add-ons have an average tenure of 10.0 months and 96.7% are month-to-month. Those with all six average 65.0 months and 3.2% are month-to-month. Selling add-ons may not reduce churn at all.
- **Tenure bands compare different customers,** not the same customers over time. The bands also cover different numbers of months.
- **These results are not used to choose model settings,** because they include customers in the test set.
