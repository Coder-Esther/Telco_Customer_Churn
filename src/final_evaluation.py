"""Fit the chosen model on all training customers, then score the test set.

The test set is used here only. Later stages read the saved predictions, and no
modelling decision may be changed because of these results.

Run from the project folder:  python -m src.final_evaluation
"""

import joblib
import pandas as pd
from sklearn.metrics import brier_score_loss

from src.baselines import NewestMonthlyFirst, split_features_target
from src.config import (
    FINAL_MODEL,
    TEST_CSV,
    TEST_PREDICTIONS_CSV,
    TEST_RESULTS_CSV,
    TRAIN_CSV,
)
from src.evaluation import bootstrap_metrics, risk_scores
from src.models import make_models

CHOSEN_MODEL = "Logistic regression"  # decided in Stage 7, before using the test set


def main():
    X_train, y_train = split_features_target(pd.read_csv(TRAIN_CSV))
    search = make_models()[CHOSEN_MODEL].fit(X_train, y_train)
    model = search.best_estimator_
    joblib.dump(model, FINAL_MODEL)
    print("Settings chosen on the training data:", search.best_params_)

    test = pd.read_csv(TEST_CSV)
    X_test, y_test = split_features_target(test)
    rule = NewestMonthlyFirst().fit(X_train, y_train)
    predictions = test[["customer_id", "churn"]].assign(
        risk=risk_scores(model, X_test), rule_score=risk_scores(rule, X_test)
    )
    predictions.to_csv(TEST_PREDICTIONS_CSV, index=False)

    results = bootstrap_metrics(y_test, predictions["risk"], predictions["rule_score"])
    results.round(4).to_csv(TEST_RESULTS_CSV, index=False)
    print(results.round(3).to_string(index=False))
    print(f"\nAverage predicted risk {predictions['risk'].mean():.3f}, "
          f"actual churn rate {y_test.mean():.3f}, "
          f"Brier score {brier_score_loss(y_test, predictions['risk']):.4f}")


if __name__ == "__main__":
    main()
