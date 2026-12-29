"""Group customers by tenure, spending and services, using k-prototypes.

Churn is never used as an input. The scaler and the clusters learn from the
training set only, and are then used to assign every customer to a segment.

Run from the project folder (it takes several minutes):
    python -m src.segmentation
"""

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from kmodes.kprototypes import KPrototypes
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from src.cleaning import INTERNET_ADDONS
from src.config import (
    CLEAN_CSV,
    RANDOM_STATE,
    SEGMENT_CHOICE_CSV,
    SEGMENTS_CSV,
    TRAIN_CSV,
)

NUMBERS = ["tenure", "monthly_charges"]
CATEGORIES = ["internet_service", "multiple_lines", *INTERNET_ADDONS]
CATEGORY_POSITIONS = list(range(len(NUMBERS), len(NUMBERS) + len(CATEGORIES)))

# How much one category mismatch counts compared with a gap between scaled numbers.
CATEGORY_WEIGHT = 0.5

N_SEGMENTS = 3  # chosen using the results in reports/segment_choice.csv
CLUSTER_COUNTS = range(2, 7)
N_RESAMPLES = 8
SILHOUETTE_SAMPLE = 2000


def make_inputs(customers, scaler):
    """Combine scaled numbers with unscaled categories in one array."""
    numbers = scaler.transform(customers[NUMBERS]).astype(object)
    return np.column_stack([numbers, customers[CATEGORIES].to_numpy(dtype=object)])


def fit_clusters(inputs, n_clusters, seed=RANDOM_STATE, n_init=3):
    """Fit k-prototypes, keeping the best of n_init random starts."""
    model = KPrototypes(
        n_clusters, gamma=CATEGORY_WEIGHT, n_init=n_init, random_state=seed
    )
    return model.fit(inputs, categorical=CATEGORY_POSITIONS)


def assign_clusters(model, inputs):
    """Give each customer the number of the nearest cluster."""
    return model.predict(inputs, categorical=CATEGORY_POSITIONS)


def mixed_distances(inputs):
    """Distance between every pair of customers, measured as k-prototypes does.

    Squared gaps between numbers, plus CATEGORY_WEIGHT for each category mismatch.
    """
    distances = np.zeros((len(inputs), len(inputs)))
    for position in range(inputs.shape[1]):
        column = inputs[:, position]
        if position in CATEGORY_POSITIONS:
            distances += CATEGORY_WEIGHT * (column[:, None] != column[None, :])
        else:
            column = column.astype(float)
            distances += (column[:, None] - column[None, :]) ** 2
    return distances


def evaluate_cluster_count(inputs, n_clusters):
    """Measure how separate and how stable the clusters are for one count."""
    model = fit_clusters(inputs, n_clusters)
    rng = np.random.default_rng(RANDOM_STATE)

    # Separation: are customers closer to their own cluster than to the next one?
    size = min(SILHOUETTE_SAMPLE, len(inputs))
    sample = rng.choice(len(inputs), size=size, replace=False)
    silhouette = silhouette_score(
        mixed_distances(inputs[sample]), model.labels_[sample], metric="precomputed"
    )

    # Stability: do we get the same groups again from a resampled set of customers?
    # The adjusted Rand index is 1 for identical groups and about 0 for random ones.
    scores = []
    for seed in range(N_RESAMPLES):
        resample = rng.choice(len(inputs), size=len(inputs), replace=True)
        other = fit_clusters(inputs[resample], n_clusters, seed=seed, n_init=2)
        scores.append(adjusted_rand_score(model.labels_, assign_clusters(other, inputs)))

    return {
        "clusters": n_clusters,
        "cost": model.cost_,
        "silhouette": silhouette,
        "stability_mean": np.mean(scores),
        "stability_lowest": np.min(scores),
    }


def name_segments(customers, labels):
    """Turn cluster numbers into names, based on what is in each cluster.

    Cluster numbers are arbitrary, so we never rely on "cluster 0" being a
    particular group.
    """
    profile = (
        customers.assign(no_internet=customers["internet_service"].eq("No"))
        .groupby(np.asarray(labels))
        .agg(no_internet=("no_internet", "mean"), tenure=("tenure", "mean"))
    )
    if len(profile) != N_SEGMENTS:
        raise ValueError(f"Expected {N_SEGMENTS} segments, found {len(profile)}")

    mostly_phone = profile["no_internet"].idxmax()
    newer, established = profile.drop(mostly_phone).sort_values("tenure").index
    return {
        mostly_phone: "Mostly phone-only",
        newer: "Newer internet",
        established: "Established internet",
    }


def main():
    train = pd.read_csv(TRAIN_CSV)
    customers = pd.read_csv(CLEAN_CSV)

    scaler = StandardScaler().fit(train[NUMBERS])
    train_inputs = make_inputs(train, scaler)

    results = Parallel(n_jobs=-1)(
        delayed(evaluate_cluster_count)(train_inputs, count) for count in CLUSTER_COUNTS
    )
    choice = pd.DataFrame(results).round(3)
    choice.to_csv(SEGMENT_CHOICE_CSV, index=False)
    print(choice.to_string(index=False))

    model = fit_clusters(train_inputs, N_SEGMENTS)
    names = name_segments(train, model.labels_)
    labels = assign_clusters(model, make_inputs(customers, scaler))
    segments = customers[["customer_id"]].assign(segment=pd.Series(labels).map(names))
    segments.to_csv(SEGMENTS_CSV, index=False)
    print("\nAll customers by segment:")
    print(segments["segment"].value_counts().to_string())


if __name__ == "__main__":
    main()
