"""Two simple baselines that the real models must beat.

Run from the project folder:  python -m src.baselines
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier

from src.config import BASELINE_RESULTS_CSV, TRAIN_CSV
from src.evaluation import cross_validate_model


def split_features_target(customers):
    """Return the inputs, and churn as 1 (left) or 0 (stayed)."""
    X = customers.drop(columns=["customer_id", "churn"])
    y = customers["churn"].eq("Yes").astype(int)
    return X, y


class NewestMonthlyFirst(ClassifierMixin, BaseEstimator):
    """Rank month-to-month customers first, and the newest first within them.

    This is a rule a manager could follow with a spreadsheet. It learns nothing
    from the data, so there is no tenure limit to tune.
    """

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        return self

    def decision_function(self, X):
        """Return a score where higher means contact sooner. Not a probability."""
        # Tenure never reaches 1,000, so every monthly customer ranks above the rest.
        is_monthly = X["contract"].eq("Month-to-month")
        return (1000 * is_monthly - X["tenure"]).to_numpy()


BASELINES = {
    "Dummy": DummyClassifier(strategy="prior"),
    "Simple rule": NewestMonthlyFirst(),
}


def main():
    X, y = split_features_target(pd.read_csv(TRAIN_CSV))
    results = pd.concat(
        [cross_validate_model(model, X, y)[0].assign(model=name)
         for name, model in BASELINES.items()],
        ignore_index=True,
    )
    results.round(4).to_csv(BASELINE_RESULTS_CSV, index=False)
    summary = results.drop(columns="fold").groupby("model").agg(["mean", "std"])
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
