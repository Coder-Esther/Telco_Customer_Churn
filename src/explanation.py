"""Explain the model overall, for single customers, and across customer groups.

A customer's services almost fully determine their monthly charge, so the model
cannot tell the two apart. Their separate weights are unreliable, but their
combined effect is not, so we always explain them together.
"""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.cleaning import INTERNET_ADDONS
from src.config import CONTACT_SHARE, RANDOM_STATE
from src.evaluation import N_FOLDS

FEATURE_GROUPS = {
    "Tenure": ["tenure"],
    "Contract": ["contract"],
    "Services and charges": [
        "monthly_charges",
        "phone_service",
        "multiple_lines",
        "internet_service",
        *INTERNET_ADDONS,
    ],
    "Billing and payment": ["paperless_billing", "payment_method"],
    "Household": ["partner", "dependents"],
    "Gender and senior": ["gender", "senior_citizen"],
}


def find_group(model_column):
    """Return the group of a model column, such as 'contract_Two year'."""
    for group, columns in FEATURE_GROUPS.items():
        for column in columns:
            if model_column == column or model_column.startswith(f"{column}_"):
                return group
    raise ValueError(f"No group for {model_column}")


def group_importance(model, X, y, n_shuffles=10):
    """Return how much PR-AUC falls when each group of features is shuffled.

    Shuffling gives each customer someone else's values, which breaks the link
    with churn. Each model is scored on customers it was not fitted on.
    """
    folds = StratifiedKFold(N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    rng = np.random.default_rng(RANDOM_STATE)
    rows = []
    for fold, (fit_rows, check_rows) in enumerate(folds.split(X, y), start=1):
        fitted = clone(model).fit(X.iloc[fit_rows], y.iloc[fit_rows])
        X_check, y_check = X.iloc[check_rows], y.iloc[check_rows]
        normal = average_precision_score(y_check, fitted.predict_proba(X_check)[:, 1])
        for group, columns in FEATURE_GROUPS.items():
            for _ in range(n_shuffles):
                shuffled = X_check.copy()
                order = rng.permutation(len(X_check))
                shuffled[columns] = X_check[columns].iloc[order].to_numpy()
                score = average_precision_score(
                    y_check, fitted.predict_proba(shuffled)[:, 1]
                )
                rows.append({"group": group, "fold": fold, "drop": normal - score})
    return pd.DataFrame(rows)


def explain_customers(model, X_train, X):
    """Return how much each group moves each customer's score from the average.

    Positive values raise the risk and negative values lower it. The units are
    log-odds, the scale on which logistic regression adds things up.
    """
    prepare, classifier = model[:-1], model[-1]
    names = model["prepare"].get_feature_names_out()
    average = prepare.transform(X_train).mean(axis=0)
    effects = pd.DataFrame(
        (prepare.transform(X) - average) * classifier.coef_[0], columns=names, index=X.index
    )
    grouped = effects.T.groupby(find_group).sum().T[list(FEATURE_GROUPS)]
    starting_score = classifier.intercept_[0] + average @ classifier.coef_[0]
    return grouped, starting_score


def pick_example_customers(predictions):
    """Pick three customers by fixed rules, so we cannot cherry-pick good ones."""
    churned = predictions[predictions["churn"] == "Yes"]
    stayed = predictions[predictions["churn"] == "No"]
    return pd.Series(
        {
            "Correct warning": churned.loc[churned["risk"].idxmax(), "customer_id"],
            "False alarm": stayed.loc[stayed["risk"].idxmax(), "customer_id"],
            "Missed churner": churned.loc[churned["risk"].idxmin(), "customer_id"],
        }
    )


def compare_groups(predictions, column, share=CONTACT_SHARE):
    """Compare how the model treats each group, using one shared contact list."""
    contacted = round(len(predictions) * share)
    table = predictions.assign(
        churned=predictions["churn"].eq("Yes"),
        on_list=predictions["risk"].rank(ascending=False, method="first") <= contacted,
    )
    rows = {}
    for name, group in table.groupby(column):
        rows[name] = {
            "customers": len(group),
            "actual_churn": group["churned"].mean(),
            "predicted_risk": group["risk"].mean(),
            "roc_auc": roc_auc_score(group["churned"], group["risk"]),
            "share_contacted": group["on_list"].mean(),
            "precision_on_list": group.loc[group["on_list"], "churned"].mean(),
            "churners_reached": group.loc[group["churned"], "on_list"].mean(),
        }
    return pd.DataFrame(rows).T.rename_axis(column)
