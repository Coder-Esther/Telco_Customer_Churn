"""Logistic regression and gradient boosting, with and without class weights.

Run from the project folder (it takes a few minutes):  python -m src.models
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.baselines import split_features_target
from src.cleaning import INTERNET_ADDONS
from src.config import (
    CV_PREDICTIONS_CSV,
    MODEL_RESULTS_CSV,
    RANDOM_STATE,
    TRAIN_CSV,
)
from src.evaluation import cross_validate_model

# total_charges is left out: it is almost exactly tenure x monthly_charges.
NUMBERS = ["tenure", "monthly_charges"]
CATEGORIES = [
    "gender",
    "senior_citizen",
    "partner",
    "dependents",
    "phone_service",
    "multiple_lines",
    "internet_service",
    *INTERNET_ADDONS,
    "contract",
    "paperless_billing",
    "payment_method",
]


def simplify_no_service(X):
    """Change 'No internet service' and 'No phone service' to 'No'.

    internet_service and phone_service already say who has no service. Repeating
    it in seven more columns would split one effect across many coefficients.
    """
    columns = ["multiple_lines", *INTERNET_ADDONS]
    return X.assign(
        **{c: X[c].replace({"No internet service": "No", "No phone service": "No"})
           for c in columns}
    )


def make_pipeline(classifier, numbers=NUMBERS, categories=CATEGORIES):
    """Join every preparation step to the model.

    Inside a pipeline, the scaler and encoder learn only from the rows the model
    is fitted on, which prevents leakage during cross-validation.
    """
    prepare = ColumnTransformer(
        [
            ("numbers", StandardScaler(), numbers),
            # drop="first" makes one option the comparison group, such as
            # "Month-to-month" for contract.
            ("categories", OneHotEncoder(drop="first", sparse_output=False), categories),
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline(
        [
            ("simplify", FunctionTransformer(simplify_no_service)),
            ("prepare", prepare),
            ("model", classifier),
        ]
    )


def tune(classifier, settings):
    """Choose the best settings by cross-validation inside the fitting data."""
    return GridSearchCV(
        make_pipeline(classifier),
        param_grid={f"model__{name}": values for name, values in settings.items()},
        scoring="average_precision",
        cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE + 1),
        n_jobs=-1,
    )


def make_models():
    """Return the four models we compare."""
    # alpha controls how strongly large coefficients are discouraged.
    logistic_settings = {"alpha": [0.1, 1, 10, 100]}
    boosting_settings = {
        "learning_rate": [0.03, 0.1],
        "max_leaf_nodes": [4, 8, 16],
        "max_iter": [100, 200],
    }
    models = {}
    for suffix, weight in [("", None), (" (weighted)", "balanced")]:
        models[f"Logistic regression{suffix}"] = tune(
            LogisticRegression(class_weight=weight, max_iter=1000), logistic_settings
        )
        models[f"Gradient boosting{suffix}"] = tune(
            HistGradientBoostingClassifier(
                class_weight=weight, early_stopping=False, random_state=RANDOM_STATE
            ),
            boosting_settings,
        )
    return models


def compare_fold_by_fold(results, model, other, metric="pr_auc"):
    """Return how much better `model` is than `other` in each fold."""
    table = results.pivot(index="fold", columns="model", values=metric)
    return table[model] - table[other]


def main():
    train = pd.read_csv(TRAIN_CSV)
    X, y = split_features_target(train)

    results = []
    predictions = train[["customer_id", "churn"]].copy()
    for name, model in make_models().items():
        print(f"Running {name}...", flush=True)
        folds, scores = cross_validate_model(model, X, y)
        results.append(folds.assign(model=name))
        predictions[name] = scores

    results = pd.concat(results, ignore_index=True)
    results.round(4).to_csv(MODEL_RESULTS_CSV, index=False)
    predictions.to_csv(CV_PREDICTIONS_CSV, index=False)

    summary = results.drop(columns="fold").groupby("model", sort=False).agg(["mean", "std"])
    print(summary.round(3).to_string())
    for name in predictions.columns[2:]:
        print(f"{name}: average predicted risk {predictions[name].mean():.3f}, "
              f"Brier score {brier_score_loss(y, predictions[name]):.4f}")
    print(f"Actual churn rate: {y.mean():.3f}")

    gain = compare_fold_by_fold(results, "Gradient boosting", "Logistic regression")
    print("\nBoosting minus logistic, PR-AUC by fold:", gain.round(4).tolist())


if __name__ == "__main__":
    main()
