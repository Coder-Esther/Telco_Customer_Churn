# Telco Customer Churn: who to contact first, and is it worth it?

**Status: in progress.** Stages 1 to 11 of 12 are complete. The final write-up is still to come. Results will be added as each stage is run.

## Business problem

A telecom company is losing customers, and its retention manager can only contact a limited number each month. This project aims to answer:

1. Which customers are most likely to leave?
2. What types of customers do we have?
3. Who should we contact first, with what offer, and is it worth the cost?

## Data

This project uses the IBM Telco Customer Churn dataset. **It is a sample dataset about a fictional company**, so the findings do not describe a real business.

It is a single snapshot with no dates. It cannot show trends over time or predict *when* a customer will leave.

The raw data is not stored in this repository. Search for "IBM Telco Customer Churn" on Kaggle, download the file, and place this CSV in `data/raw/`:

`WA_Fn-UseC_-Telco-Customer-Churn.csv`

## Setup (Windows PowerShell, Python 3.14)

```powershell
py -3.14 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run it

Clean the data and create the train/test split:

```powershell
.venv\Scripts\python.exe -m src.prepare_data
```

Load the data into SQLite and run the business queries:

```powershell
.venv\Scripts\python.exe -m src.run_queries
```

Group customers into segments (this takes several minutes):

```powershell
.venv\Scripts\python.exe -m src.segmentation
```

Score the baselines:

```powershell
.venv\Scripts\python.exe -m src.baselines
```

Train and compare the models (this takes a few minutes):

```powershell
.venv\Scripts\python.exe -m src.models
```

Score the chosen model on the test set:

```powershell
.venv\Scripts\python.exe -m src.final_evaluation
```

Create the contact list:

```powershell
.venv\Scripts\python.exe -m src.retention
```

Export the CSV files for Power BI (saved in `data/processed/power_bi`):

```powershell
.venv\Scripts\python.exe -m src.export_power_bi
```

Open the dashboard:

```powershell
.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

![Dashboard with a ranked contact list and adjustable assumptions](reports/figures/18_dashboard.jpg)

Run the tests:

```powershell
.venv\Scripts\python.exe -m pytest
```

Every cleaning decision is explained in the [cleaning log](reports/cleaning_log.md). The query results are explained in the [SQL findings](reports/sql_findings.md), and the charts in the [exploration notebook](notebooks/02_exploration.ipynb). The customer groups are described in the [segmentation notebook](notebooks/03_segmentation.ipynb), and the simple rule our models must beat in the [baselines notebook](notebooks/04_baselines.ipynb). The model comparison is in the [models notebook](notebooks/05_models.ipynb), and the test results in the [final evaluation notebook](notebooks/06_final_evaluation.ipynb). What drives the predictions, and how the model treats different groups, is in the [explanation notebook](notebooks/07_explanation.ipynb). Who to contact, and whether it is worth the cost, is in the [retention plan notebook](notebooks/08_retention_plan.ipynb).

## Folders

| Folder | Contents |
|---|---|
| `data/raw` | Original data, never edited, not committed |
| `data/processed` | Data produced by the code, not committed |
| `notebooks` | Exploration |
| `sql` | Business queries |
| `src` | Reusable code |
| `tests` | Automated tests |
| `streamlit_app.py` | Dashboard |
| `reports` | Cleaning log, SQL findings and results, and saved charts |
