"""Clean the raw data, split it, and save the results.

Run from the project folder:  python -m src.prepare_data
"""

from sklearn.model_selection import train_test_split

from src.cleaning import check_customers, clean_customers, load_raw
from src.config import (
    CLEAN_CSV,
    PROCESSED_DIR,
    RANDOM_STATE,
    TEST_CSV,
    TEST_SIZE,
    TRAIN_CSV,
)


def split_customers(df):
    """Split into train and test sets with the same churn rate in each."""
    return train_test_split(
        df,
        test_size=TEST_SIZE,
        stratify=df["churn"],
        random_state=RANDOM_STATE,
    )


def main():
    customers = clean_customers(load_raw())
    check_customers(customers)
    train, test = split_customers(customers)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for name, data, path in [
        ("All customers", customers, CLEAN_CSV),
        ("Training set", train, TRAIN_CSV),
        ("Test set", test, TEST_CSV),
    ]:
        data.to_csv(path, index=False)
        churn_rate = (data["churn"] == "Yes").mean()
        print(f"{name}: {len(data):,} rows, churn rate {churn_rate:.1%}")


if __name__ == "__main__":
    main()
