"""Load the clean data into SQLite, run every query in sql/, and save the results.

Run from the project folder:  python -m src.run_queries
"""

import sqlite3
from contextlib import closing

import pandas as pd

from src.config import CLEAN_CSV, DATABASE, SQL_DIR, SQL_RESULTS_DIR


def load_customers(customers, connection):
    """Write the customers to a table, replacing any earlier version."""
    customers.to_sql("customers", connection, if_exists="replace", index=False)


def run_query(path, connection):
    """Run one .sql file and return the result as a DataFrame."""
    return pd.read_sql_query(path.read_text(encoding="utf-8"), connection)


def main():
    if not CLEAN_CSV.exists():
        raise FileNotFoundError("Run 'python -m src.prepare_data' first.")

    SQL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    # closing() makes sure the database file is released when we finish.
    with closing(sqlite3.connect(DATABASE)) as connection:
        load_customers(pd.read_csv(CLEAN_CSV), connection)
        for path in sorted(SQL_DIR.glob("*.sql")):
            result = run_query(path, connection)
            result.to_csv(SQL_RESULTS_DIR / f"{path.stem}.csv", index=False)
            print(f"\n{path.stem}\n{result.to_string(index=False)}")


if __name__ == "__main__":
    main()
