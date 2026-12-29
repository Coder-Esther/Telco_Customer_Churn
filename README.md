# Telco customer churn: who to contact first, and is it worth it?

A telecom company is losing customers, and its retention manager can only contact a limited number each month. This project predicts who is likely to leave, groups customers into segments, and works out who is worth contacting.

**Tools:** Python, SQL (SQLite), scikit-learn, Streamlit

![Dashboard with a ranked contact list and adjustable assumptions](reports/figures/18_dashboard.jpg)

> **About the data:** this is IBM's Telco Customer Churn dataset, a sample about a **fictional company**. The findings do not describe a real business.

**Short on time?** Read the [one-page summary for the manager](reports/manager_summary.md).

## Key results

| Question | Answer |
|---|---|
| Who is most likely to leave? | Customers who are new, on month-to-month contracts, and have fiber internet |
| What types of customers are there? | Three groups. "Newer internet" customers churn most (44.5%) |
| Does the model beat a simple rule? | Yes, at ranking customers overall. For the top 10% alone, the test set is too small to be sure |
| Is a retention offer worth it? | Only if it works well enough. Under our assumptions, it must save about 15.4% of the contacted customers who would otherwise leave, just to break even |

**Recommendation:** run an A/B test on the contact list before paying for a full launch.

## What we found

- **26.5%** of the 7,043 customers churned. They represented **$139,131** in monthly charges, or 30.5% of the total.
- **Contract:** 42.7% of month-to-month customers churned, compared with 2.8% on two-year contracts.
- **Price is misleading on its own.** Customers paying more churn more overall. But among fiber customers, and among DSL customers, those paying more churn *less*. Fiber costs more and has much higher churn, which creates the overall pattern (Simpson's paradox).

| Segment | Customers | Churn rate | Average monthly charge |
|---|---|---|---|
| Newer internet | 3,065 | 44.5% | $68 |
| Established internet | 2,407 | 16.1% | $89 |
| Mostly phone-only | 1,571 | 7.5% | $21 |

![Churn rate by monthly charge and internet service](reports/figures/05_churn_by_charge_and_internet.png)

## The model

We compared logistic regression and gradient boosting, with and without class weights, against a simple rule: *contact month-to-month customers first, starting with the newest*.

Cross-validation on the training data:

| | PR-AUC | ROC-AUC | Precision in the top 10% |
|---|---|---|---|
| Random order | 0.265 | 0.500 | 26.5% |
| Simple rule | 0.513 | 0.777 | 60.1% |
| **Logistic regression (chosen)** | **0.659** | **0.845** | **75.4%** |
| Gradient boosting | 0.666 | 0.849 | 76.5% |

- **Why not boosting?** Before comparing them, we decided it had to improve PR-AUC by at least 0.01. It gained 0.008, so we chose the simpler model.
- **Why no class weights?** They did not improve the ranking, and they raised the average predicted risk to 41.7%, when 26.5% of customers churned.

The test set was used once, for the chosen model and the simple rule (95% ranges in brackets):

| | Model | Simple rule | Difference |
|---|---|---|---|
| PR-AUC | 0.626 (0.570 to 0.678) | 0.544 (0.493 to 0.596) | 0.082 (0.029 to 0.134) |
| ROC-AUC | 0.838 (0.814 to 0.860) | 0.792 (0.766 to 0.817) | 0.046 (0.025 to 0.067) |
| Precision in the top 10% | 71.6% (63.8% to 79.4%) | 64.9% (57.0% to 72.3%) | 6.8 points (−2.5 to 16.8) |

The predicted risks are well calibrated: the average was 26.8%, and 26.5% churned.

![Predicted and actual churn](reports/figures/12_calibration.png)

**What drives the predictions?** Mostly services with charges, and tenure, then contract. This shows what the model uses, not what *causes* churn. Gender and senior status added nothing to accuracy, so a real company should leave them out.

## The retention plan

`expected net value = risk × success rate × value of keeping the customer − offer cost`

The data contains no offers, so these are **assumptions**: an offer costs $50, it works on 20% of customers who would have left, and a saved customer stays 12 more months at a 50% profit margin.

If they were true, contacting 512 of the 5,174 current customers would cost $25,600 and bring in about $7,600 after costs. If the offer worked on only 10%, nobody would be worth contacting.

![How the plan changes with offer cost and success rate](reports/figures/17_assumptions.png)

**The A/B test we need:** split the contact list at random, give one half the offer, then compare churn and profit. Detecting a 20% success rate takes about 253 customers per group, and the full list has 256 per group. An offer that suits only some customers needs longer: the free trial of security and tech support fits 379 customers, so it needs more than one month's list.

## Limitations

- **One snapshot, no dates.** We cannot say *when* someone will leave, or show trends. A real company should test the model on later customers.
- **No cause and effect.** Customers with tech support churn less, but we cannot say that tech support keeps them. Only an experiment could show that.
- **The dollar results depend on assumptions** that have not been tested.
- **The contact list cannot be checked with this data.** It assumes current customers who look like past churners will leave at a similar rate.
- **The test set is small for the top 10%.** Only 141 customers are on that list.
- **The segments are simple.** "Mostly phone-only" is close to the rule "has no internet service".
- **Fairness was checked for gender and senior status only.** Seniors are contacted about three times as often. They also churn more, and the list is about equally accurate for both groups.

## Run it

You need Windows PowerShell and Python 3.14. First, search for "IBM Telco Customer Churn" on Kaggle, download the file, and put this CSV in `data/raw/`:

`WA_Fn-UseC_-Telco-Customer-Churn.csv`

Set up the project:

```powershell
py -3.14 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run each step in this order. Segmentation and models take a few minutes each.

```powershell
.venv\Scripts\python.exe -m src.prepare_data
.venv\Scripts\python.exe -m src.run_queries
.venv\Scripts\python.exe -m src.segmentation
.venv\Scripts\python.exe -m src.baselines
.venv\Scripts\python.exe -m src.models
.venv\Scripts\python.exe -m src.final_evaluation
.venv\Scripts\python.exe -m src.retention
.venv\Scripts\python.exe -m src.export_power_bi
```

Open the dashboard:

```powershell
.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

Run the tests:

```powershell
.venv\Scripts\python.exe -m pytest
```

## Project guide

| Step | Where to look |
|---|---|
| Data checks and cleaning decisions | [Notebook 1](notebooks/01_data_checks.ipynb), [cleaning log](reports/cleaning_log.md) |
| SQL business questions | [Queries](sql), [findings](reports/sql_findings.md) |
| Exploration | [Notebook 2](notebooks/02_exploration.ipynb) |
| Customer segments | [Notebook 3](notebooks/03_segmentation.ipynb) |
| Baselines and models | [Notebook 4](notebooks/04_baselines.ipynb), [Notebook 5](notebooks/05_models.ipynb) |
| Final test and calibration | [Notebook 6](notebooks/06_final_evaluation.ipynb) |
| What drives the predictions, and fairness | [Notebook 7](notebooks/07_explanation.ipynb) |
| Retention plan and A/B test | [Notebook 8](notebooks/08_retention_plan.ipynb) |

Reusable code is in `src`, and tests are in `tests`. The raw and processed data are not stored in this repository.
