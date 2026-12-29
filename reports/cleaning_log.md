# Cleaning log

What we found in the raw data, what we decided, and why. The evidence is in `notebooks/01_data_checks.ipynb` and the rules are in `src/cleaning.py`.

**Result:** 7,043 customers in, 7,043 customers out. No rows were removed.

| # | What we found | Decision | Why |
|---|---|---|---|
| 1 | `TotalCharges` loads as text because 11 rows contain a single space | Convert it to a number | Totals must be numeric to be used in calculations |
| 2 | All 11 blank totals belong to the 11 customers with `tenure` 0 | Set these totals to 0 | They have probably not been billed yet. This is an inference, not something the data states |
| 3 | A blank total for a customer with `tenure` above 0 would be a real gap (none exist today) | Stop with an error | Filling it with 0 would hide a data problem |
| 4 | No repeated customer IDs, but 22 rows repeat another customer's details | Keep them | They have different IDs and all have 1 month of tenure, so they are plausibly different people |
| 5 | `SeniorCitizen` is 0/1 while similar columns use Yes/No | Change it to Yes/No | It is a category, not a quantity |
| 6 | "No internet service" and "No phone service" appear beside "No" | Keep them separate | Being unable to have an add-on is different from choosing not to have it |
| 7 | Column names mix styles, such as `customerID` and `tenure` | Use snake_case, such as `customer_id` | Consistent names are easier to use in Python and SQL |
| 8 | Total charges are almost equal to `tenure` x monthly charges (correlation 0.9996) | Keep the column, but leave it out of the models | It adds little new information and makes model coefficients harder to interpret |

## Checked, with no problems found

- Spelling, capital letters and extra spaces in the categories
- Phone and internet columns that contradict each other
- Negative or zero monthly charges, and negative tenure or totals

## Train/test split

- 80% training (5,634 customers) and 20% test (1,409 customers).
- Stratified, so the churn rate is 26.5% in both.
- Made before exploration, so patterns in the test set cannot influence our choices.
- The cleaning rules use fixed logic for each row. They do not learn averages or other values from the data, so cleaning before splitting does not leak information.

**Known limitation:** 13 test customers have the same details as someone in the training set. They have different IDs, so we treat them as different people and keep them.
