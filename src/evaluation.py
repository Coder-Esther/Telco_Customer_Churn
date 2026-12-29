"""Metrics and cross-validation, shared by the baselines and the models."""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.config import CONTACT_SHARE, RANDOM_STATE

N_FOLDS = 5


def churners_in_top(y_true, scores, share=CONTACT_SHARE):
    """Return (customers contacted, churners among them) for the top share.

    A simple rule gives many customers the same score. When only some of a tied
    group fit on the list, we count the average result of picking them at random.
    """
    table = pd.DataFrame({"churned": np.asarray(y_true), "score": np.asarray(scores)})
    contacted = max(1, round(len(table) * share))
    groups = table.groupby("score")["churned"].agg(["size", "mean"])

    places_left = contacted
    churners = 0.0
    for size, churn_rate in groups.sort_index(ascending=False).to_numpy():
        chosen = min(size, places_left)
        churners += chosen * churn_rate
        places_left -= chosen
        if places_left == 0:
            break
    return contacted, churners


def score_predictions(y_true, scores):
    """Return every ranking metric for one set of predictions."""
    contacted, churners = churners_in_top(y_true, scores)
    return {
        "pr_auc": average_precision_score(y_true, scores),
        "roc_auc": roc_auc_score(y_true, scores),
        "precision_top10": churners / contacted,
        "recall_top10": churners / np.sum(y_true),
    }


def risk_scores(model, X):
    """Return one score per customer, where higher means more likely to churn."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def cross_validate_model(model, X, y):
    """Fit on four fifths of the data, score on the rest, and repeat five times.

    Every model gets the same folds, so the comparison is fair. Returns the
    metrics for each fold, and one score per customer from a model that was not
    fitted on that customer.
    """
    folds = StratifiedKFold(N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    results = []
    all_scores = pd.Series(index=X.index, dtype=float)
    for fold, (fit_rows, check_rows) in enumerate(folds.split(X, y), start=1):
        fitted = clone(model).fit(X.iloc[fit_rows], y.iloc[fit_rows])
        scores = risk_scores(fitted, X.iloc[check_rows])
        all_scores.iloc[check_rows] = scores
        results.append({"fold": fold, **score_predictions(y.iloc[check_rows], scores)})
    return pd.DataFrame(results), all_scores
