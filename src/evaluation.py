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


def calibration_table(y_true, risks, n_groups=10):
    """Compare predicted and actual churn in equal-sized groups, lowest risk first."""
    table = pd.DataFrame({"churned": np.asarray(y_true), "risk": np.asarray(risks)})
    # Ranking first means tied risks cannot make two group edges identical.
    table["group"] = pd.qcut(table["risk"].rank(method="first"), n_groups, labels=False) + 1
    return table.groupby("group").agg(
        customers=("churned", "size"), predicted=("risk", "mean"), actual=("churned", "mean")
    )


def share_reached(y_true, scores, shares):
    """Return the share of all churners reached when contacting each share."""
    total = np.sum(y_true)
    return [churners_in_top(y_true, scores, share)[1] / total for share in shares]


def bootstrap_metrics(y_true, model_scores, rule_scores, n_resamples=2000):
    """Return each metric with a 95% range, for the model, the rule and the gap.

    We redraw the customers at random many times and score each new set. The range
    covers the middle 95% of the results. The model and the rule always get the
    same customers, so the gap between them is a fair comparison.
    """
    y_true, model_scores, rule_scores = map(np.asarray, (y_true, model_scores, rule_scores))

    def score_all(rows):
        model = score_predictions(y_true[rows], model_scores[rows])
        rule = score_predictions(y_true[rows], rule_scores[rows])
        return {
            **{("Model", metric): value for metric, value in model.items()},
            **{("Simple rule", metric): value for metric, value in rule.items()},
            **{("Difference", metric): model[metric] - rule[metric] for metric in model},
        }

    rng = np.random.default_rng(RANDOM_STATE)
    size = len(y_true)
    resampled = pd.DataFrame(
        [score_all(rng.integers(0, size, size)) for _ in range(n_resamples)]
    )
    result = pd.DataFrame(
        {
            "estimate": pd.Series(score_all(np.arange(size))),
            "low": resampled.quantile(0.025),
            "high": resampled.quantile(0.975),
        }
    )
    return result.rename_axis(["name", "metric"]).reset_index()
