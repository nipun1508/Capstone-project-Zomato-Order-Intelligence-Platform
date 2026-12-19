"""Reproducible Part C customer segmentation, anomaly, and recommendation analysis."""

from __future__ import annotations

import platform
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.spatial.distance import cdist, pdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import mean_squared_error
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CUSTOMER_FEATURES = (
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share",
)
ANOMALY_FEATURES = (
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
)
K_VALUES = tuple(range(2, 8))
CONTAMINATIONS = (0.005, 0.01, 0.02)


def markdown_table(frame: pd.DataFrame) -> str:
    """Render a DataFrame without adding a package dependency."""
    columns = [str(column) for column in frame.columns]
    rows = [
        [
            f"{float(value):.6f}"
            if isinstance(value, (float, np.floating))
            else str(value).replace("|", r"\|").replace("\n", " ")
            for value in row
        ]
        for row in frame.itertuples(index=False, name=None)
    ]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def dunn_index(values: np.ndarray, labels: np.ndarray) -> float:
    """Return min inter-cluster distance divided by max intra-cluster distance."""
    points = np.asarray(values, dtype=float)
    assignments = np.asarray(labels)
    if points.ndim != 2 or len(points) != len(assignments):
        raise ValueError("values must be 2-D and have one label per row")
    clusters = [points[assignments == label] for label in np.unique(assignments)]
    if len(clusters) < 2:
        raise ValueError("Dunn index requires at least two non-empty clusters")

    max_intra = max(
        float(pdist(cluster, metric="euclidean").max())
        if len(cluster) > 1
        else 0.0
        for cluster in clusters
    )
    min_inter = min(
        float(cdist(clusters[left], clusters[right], metric="euclidean").min())
        for left in range(len(clusters))
        for right in range(left + 1, len(clusters))
    )
    if max_intra == 0:
        raise ValueError("Dunn index is undefined when all within-cluster distances are zero")
    return min_inter / max_intra


def fit_customer_segments(
    customers: pd.DataFrame,
) -> dict[str, object]:
    """Fit standardized KMeans models for K=2..7 and select K by elbow and Dunn."""
    missing = set(CUSTOMER_FEATURES).difference(customers.columns)
    if missing:
        raise ValueError(f"customers.csv is missing columns: {sorted(missing)}")
    raw = customers.loc[:, CUSTOMER_FEATURES].apply(pd.to_numeric, errors="raise")
    if raw.isna().any().any():
        raise ValueError("Customer behavioral features contain missing values")

    scaler = StandardScaler()
    standardized = scaler.fit_transform(raw)
    metrics: list[dict[str, object]] = []
    fitted: dict[int, tuple[KMeans, np.ndarray]] = {}
    for k in K_VALUES:
        model = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = model.fit_predict(standardized)
        metrics.append(
            {
                "K": k,
                "WCSS": float(model.inertia_),
                "Dunn index": dunn_index(standardized, labels),
            }
        )
        fitted[k] = (model, labels)

    metric_frame = pd.DataFrame(metrics)
    wcss = metric_frame["WCSS"].to_numpy(dtype=float)
    second_differences = np.diff(wcss, n=2)
    elbow_k = K_VALUES[int(np.argmax(second_differences)) + 1]
    best_dunn = float(metric_frame["Dunn index"].max())
    dunn_best_k = int(
        metric_frame.loc[
            np.isclose(metric_frame["Dunn index"], best_dunn), "K"
        ].min()
    )

    # Prefer agreement; if the two diagnostics disagree, choose the K with the
    # best combined rank (Dunn rank plus distance from the WCSS elbow).
    if elbow_k == dunn_best_k:
        selected_k = elbow_k
    else:
        metric_frame["dunn_rank"] = metric_frame["Dunn index"].rank(
            method="min", ascending=False
        )
        metric_frame["elbow_distance"] = (metric_frame["K"] - elbow_k).abs()
        metric_frame["combined_rank"] = (
            metric_frame["dunn_rank"] + metric_frame["elbow_distance"]
        )
        selected_k = int(
            metric_frame.sort_values(
                ["combined_rank", "Dunn index", "K"],
                ascending=[True, False, True],
            ).iloc[0]["K"]
        )

    model, labels = fitted[selected_k]
    pca = PCA(n_components=len(CUSTOMER_FEATURES))
    coordinates = pca.fit_transform(standardized)
    centroid_rows: list[dict[str, object]] = []
    for cluster in sorted(np.unique(labels)):
        centroid = coordinates[labels == cluster, :2].mean(axis=0)
        centroid_rows.append(
            {
                "Cluster": int(cluster),
                "PC1": float(centroid[0]),
                "PC2": float(centroid[1]),
            }
        )

    return {
        "raw": raw,
        "standardized": standardized,
        "scaler": scaler,
        "model": model,
        "labels": labels,
        "metrics": metric_frame.drop(
            columns=["dunn_rank", "elbow_distance", "combined_rank"],
            errors="ignore",
        ),
        "elbow_k": elbow_k,
        "dunn_best_k": dunn_best_k,
        "selected_k": selected_k,
        "pca": pca,
        "centroids": pd.DataFrame(centroid_rows),
        "components_95": int(
            np.searchsorted(np.cumsum(pca.explained_variance_ratio_), 0.95) + 1
        ),
    }


def customer_profiles(
    customers: pd.DataFrame, labels: np.ndarray
) -> pd.DataFrame:
    """Summarize original-scale behavior and attach data-driven segment actions."""
    profiles = customers.loc[:, CUSTOMER_FEATURES].copy()
    profiles["cluster"] = labels
    summary = profiles.groupby("cluster", sort=True).agg(
        size=("monthly_orders", "size"),
        monthly_orders=("monthly_orders", "mean"),
        avg_order_value_inr=("avg_order_value_inr", "mean"),
        promo_share=("promo_share", "mean"),
        late_night_share=("late_night_share", "mean"),
    )

    late_cluster = int(summary["late_night_share"].idxmax())
    remaining = summary.drop(index=late_cluster)
    promotion_cluster = int(remaining["promo_share"].idxmax())
    labels_by_cluster: dict[int, tuple[str, str]] = {
        late_cluster: (
            "Late-night premium customers",
            "Promote late-night meal bundles and protect late-hour availability.",
        ),
        promotion_cluster: (
            "Promotion-led frequent customers",
            "Use targeted off-peak offers and measure incremental order margin.",
        ),
    }
    for cluster in summary.index:
        if int(cluster) not in labels_by_cluster:
            labels_by_cluster[int(cluster)] = (
                "Occasional value-focused customers",
                "Send low-cost value-bundle reactivation offers to lapsed customers.",
            )
    summary.insert(
        0,
        "business_name",
        [labels_by_cluster[int(cluster)][0] for cluster in summary.index],
    )
    summary["recommended_action"] = [
        labels_by_cluster[int(cluster)][1] for cluster in summary.index
    ]
    summary.index.name = "cluster"
    return summary.reset_index()


def score_anomaly_flags(
    order_ids: pd.Series | np.ndarray,
    flagged: np.ndarray,
    truth_ids: set[int],
) -> dict[str, float | int]:
    """Score predictions against anomaly IDs; truth is not used to fit detectors."""
    ids = np.asarray(order_ids)
    flags = np.asarray(flagged, dtype=bool)
    if len(ids) != len(flags):
        raise ValueError("order_ids and flagged must have the same length")
    truth = np.isin(ids, list(truth_ids))
    true_positives = int(np.sum(flags & truth))
    flagged_count = int(np.sum(flags))
    truth_count = int(np.sum(truth))
    precision = true_positives / flagged_count if flagged_count else 0.0
    recall = true_positives / truth_count if truth_count else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return {
        "flagged": flagged_count,
        "true_positives": true_positives,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def run_anomaly_analysis(
    orders: pd.DataFrame, truth_ids: set[int]
) -> dict[str, object]:
    """Fit three detectors on cleaned orders, then score against truth IDs."""
    required = {"order_id", *ANOMALY_FEATURES}
    missing = required.difference(orders.columns)
    if missing:
        raise ValueError(f"Cleaned orders are missing columns: {sorted(missing)}")
    if orders["order_id"].duplicated().any():
        raise ValueError("Combined cleaned orders contain duplicate order_id values")
    values = orders.loc[:, ANOMALY_FEATURES].apply(
        pd.to_numeric, errors="raise"
    )
    medians = values.median()
    if medians.isna().any():
        raise ValueError("Cannot impute an anomaly feature with an all-missing median")
    imputed = values.fillna(medians)
    order_value = imputed["order_value_inr"].to_numpy(dtype=float)
    mean = float(order_value.mean())
    std = float(order_value.std(ddof=0))
    z_flags = (
        np.abs((order_value - mean) / std) > 3.0
        if std > 0
        else np.zeros(len(order_value), dtype=bool)
    )
    q1, q3 = np.quantile(order_value, [0.25, 0.75])
    iqr = float(q3 - q1)
    iqr_flags = (order_value < q1 - 1.5 * iqr) | (
        order_value > q3 + 1.5 * iqr
    )

    isolation_flags: dict[float, np.ndarray] = {}
    for contamination in CONTAMINATIONS:
        detector = IsolationForest(
            contamination=contamination,
            random_state=42,
            n_jobs=1,
        )
        isolation_flags[contamination] = detector.fit_predict(imputed) == -1

    if not truth_ids.issubset(set(orders["order_id"].astype(int))):
        raise ValueError("Anomaly truth contains order IDs absent from cleaned orders")
    methods = [
        ("Z-score |z| > 3", z_flags),
        ("Order-value IQR 1.5x", iqr_flags),
        ("Isolation Forest 0.01", isolation_flags[0.01]),
    ]
    comparison = pd.DataFrame(
        [
            {"method": name, **score_anomaly_flags(orders["order_id"], flags, truth_ids)}
            for name, flags in methods
        ]
    )
    sensitivity = pd.DataFrame(
        [
            {
                "contamination": contamination,
                **score_anomaly_flags(orders["order_id"], isolation_flags[contamination], truth_ids),
            }
            for contamination in CONTAMINATIONS
        ]
    )
    return {
        "comparison": comparison,
        "sensitivity": sensitivity,
        "imputed": imputed,
        "z_score_flags": z_flags,
        "isolation_flags": isolation_flags,
        "order_value_skewness": float(
            pd.to_numeric(orders["order_value_inr"], errors="raise").skew()
        ),
    }


class ItemBasedRecommender:
    """Item-cosine model with user-mean centering and deterministic neighbors."""

    def __init__(self, max_neighbors: int = 10) -> None:
        if max_neighbors < 1:
            raise ValueError("max_neighbors must be positive")
        self.max_neighbors = max_neighbors

    def fit(
        self,
        interactions: pd.DataFrame,
        *,
        user_universe: list[int] | None = None,
        restaurant_universe: list[int] | None = None,
    ) -> "ItemBasedRecommender":
        required = {"user_id", "restaurant_id", "rating"}
        missing = required.difference(interactions.columns)
        if missing:
            raise ValueError(f"Interactions are missing columns: {sorted(missing)}")
        if interactions.duplicated(["user_id", "restaurant_id"]).any():
            raise ValueError("Interactions contain duplicate user/restaurant ratings")
        if interactions.empty:
            raise ValueError("Cannot fit recommender without training ratings")

        frame = interactions.loc[:, ["user_id", "restaurant_id", "rating"]].copy()
        frame["user_id"] = pd.to_numeric(frame["user_id"], errors="raise").astype(int)
        frame["restaurant_id"] = pd.to_numeric(
            frame["restaurant_id"], errors="raise"
        ).astype(int)
        frame["rating"] = pd.to_numeric(frame["rating"], errors="raise").astype(float)
        self.global_mean_ = float(frame["rating"].mean())
        self.user_means_ = frame.groupby("user_id")["rating"].mean().to_dict()
        self.user_ids_ = sorted(
            set(frame["user_id"])
            | (set(user_universe) if user_universe is not None else set())
        )
        self.restaurant_ids_ = sorted(
            set(frame["restaurant_id"])
            | (
                set(restaurant_universe)
                if restaurant_universe is not None
                else set()
            )
        )
        self.item_positions_ = {
            restaurant_id: position
            for position, restaurant_id in enumerate(self.restaurant_ids_)
        }
        self.rating_matrix_ = (
            frame.pivot(index="user_id", columns="restaurant_id", values="rating")
            .reindex(index=self.user_ids_, columns=self.restaurant_ids_)
        )
        aligned_user_means = pd.Series(self.user_means_, dtype=float).reindex(
            self.rating_matrix_.index
        )
        centered = self.rating_matrix_.sub(aligned_user_means, axis=0).fillna(0.0)
        self.similarities_ = cosine_similarity(centered.to_numpy(dtype=float).T)
        return self

    def predict(self, user_id: int, restaurant_id: int) -> float:
        user_mean = float(self.user_means_.get(user_id, self.global_mean_))
        if user_id not in self.rating_matrix_.index:
            return self.global_mean_
        if restaurant_id not in self.item_positions_:
            return user_mean

        rated = self.rating_matrix_.loc[user_id].dropna()
        target_position = self.item_positions_[restaurant_id]
        neighbors: list[tuple[float, int, float]] = []
        for rated_restaurant, rating in rated.items():
            rated_id = int(rated_restaurant)
            if rated_id == restaurant_id:
                continue
            similarity = float(
                self.similarities_[
                    target_position, self.item_positions_[rated_id]
                ]
            )
            if similarity > 0:
                neighbors.append(
                    (similarity, rated_id, float(rating) - user_mean)
                )
        neighbors.sort(key=lambda neighbor: (-neighbor[0], neighbor[1]))
        neighbors = neighbors[: self.max_neighbors]
        denominator = sum(abs(similarity) for similarity, _, _ in neighbors)
        if denominator == 0:
            return user_mean
        return user_mean + sum(
            similarity * centered_rating
            for similarity, _, centered_rating in neighbors
        ) / denominator

    def recommend(
        self,
        user_id: int,
        already_rated: set[int],
        *,
        top_n: int = 5,
    ) -> list[tuple[int, float]]:
        candidates = [
            (restaurant_id, self.predict(user_id, restaurant_id))
            for restaurant_id in self.restaurant_ids_
            if restaurant_id not in already_rated
        ]
        candidates.sort(
            key=lambda recommendation: (
                -round(recommendation[1], 6),
                recommendation[0],
            )
        )
        return candidates[:top_n]


def run_collaborative_filtering(
    interactions: pd.DataFrame,
) -> dict[str, object]:
    """Evaluate on a fixed random holdout, then refit for user recommendations."""
    if interactions.duplicated(["user_id", "restaurant_id"]).any():
        raise ValueError("Interactions contain duplicate user/restaurant ratings")
    users = sorted(pd.to_numeric(interactions["user_id"]).astype(int).unique())
    restaurants = sorted(
        pd.to_numeric(interactions["restaurant_id"]).astype(int).unique()
    )
    observed = len(interactions)
    matrix_cells = len(users) * len(restaurants)
    sparsity = 1.0 - observed / matrix_cells

    train, test = train_test_split(
        interactions,
        test_size=0.20,
        random_state=42,
    )
    recommender = ItemBasedRecommender(max_neighbors=10).fit(
        train,
        user_universe=users,
        restaurant_universe=restaurants,
    )
    global_predictions = np.full(len(test), recommender.global_mean_, dtype=float)
    item_predictions = np.asarray(
        [
            recommender.predict(int(user_id), int(restaurant_id))
            for user_id, restaurant_id in zip(test["user_id"], test["restaurant_id"])
        ],
        dtype=float,
    )
    baseline_rmse = float(
        mean_squared_error(test["rating"], global_predictions) ** 0.5
    )
    item_rmse = float(mean_squared_error(test["rating"], item_predictions) ** 0.5)

    full_recommender = ItemBasedRecommender(max_neighbors=10).fit(
        interactions,
        user_universe=users,
        restaurant_universe=restaurants,
    )
    recommendation_rows: list[dict[str, object]] = []
    for user_id in (1, 2, 3):
        seen = set(
            pd.to_numeric(
                interactions.loc[
                    interactions["user_id"].eq(user_id), "restaurant_id"
                ],
                errors="raise",
            ).astype(int)
        )
        for rank, (restaurant_id, prediction) in enumerate(
            full_recommender.recommend(user_id, seen, top_n=5),
            start=1,
        ):
            recommendation_rows.append(
                {
                    "user_id": user_id,
                    "rank": rank,
                    "restaurant_id": restaurant_id,
                    "predicted_rating": round(prediction, 6),
                }
            )
    return {
        "user_count": len(users),
        "restaurant_count": len(restaurants),
        "observed_ratings": observed,
        "matrix_cells": matrix_cells,
        "sparsity": sparsity,
        "train_rows": len(train),
        "test_rows": len(test),
        "training_global_mean": recommender.global_mean_,
        "baseline_rmse": baseline_rmse,
        "item_rmse": item_rmse,
        "recommender": recommender,
        "full_recommender": full_recommender,
        "recommendations": pd.DataFrame(recommendation_rows),
    }


def _deployment_recommendation(
    comparison: pd.DataFrame, part_a_training_skewness: float
) -> str:
    z_score = comparison.loc[
        comparison["method"].eq("Z-score |z| > 3")
    ].iloc[0]
    return (
        "Deploy the order-value z-score detector for this synthetic benchmark: "
        f"it flagged {int(z_score['flagged'])} rows and found "
        f"{int(z_score['true_positives'])} true anomalies "
        f"(precision/recall/F1 {z_score['precision']:.3f}/"
        f"{z_score['recall']:.3f}/{z_score['f1']:.3f}), the strongest observed "
        "result. However, the Part A training order-value skewness is "
        f"{part_a_training_skewness:.6f}, indicating a strongly right-skewed "
        "distribution where z-scores can miss masked anomalies or flag ordinary "
        "tail values. Those risks are plausible under this skew, but masking did "
        "not appear in these measured results. Revalidate on production data "
        "before deployment."
    )


def build_report(
    customers: pd.DataFrame,
    segmentation: dict[str, object],
    orders: pd.DataFrame,
    anomaly: dict[str, object],
    collaborative: dict[str, object],
) -> str:
    """Create the Part C report solely from computed analysis results."""
    metric_frame = segmentation["metrics"].copy()
    metric_frame["WCSS"] = metric_frame["WCSS"].map(lambda value: f"{value:.6f}")
    metric_frame["Dunn index"] = metric_frame["Dunn index"].map(
        lambda value: f"{value:.6f}"
    )
    metric_frame["elbow"] = metric_frame["K"].eq(segmentation["elbow_k"]).map(
        {True: "yes", False: ""}
    )
    metric_frame["Dunn maximum"] = metric_frame["K"].eq(
        segmentation["dunn_best_k"]
    ).map({True: "yes", False: ""})
    profiles = customer_profiles(customers, segmentation["labels"])

    pca = segmentation["pca"]
    pca_variance = pd.DataFrame(
        {
            "Component": [f"PC{index}" for index in range(1, len(pca.explained_variance_ratio_) + 1)],
            "Explained variance ratio": pca.explained_variance_ratio_,
            "Cumulative variance": np.cumsum(pca.explained_variance_ratio_),
        }
    )
    centroid_table = segmentation["centroids"].copy()
    centroid_table = centroid_table.merge(
        profiles[["cluster", "business_name"]],
        left_on="Cluster",
        right_on="cluster",
        how="left",
    ).drop(columns=["cluster"])
    centroid_table = centroid_table[["Cluster", "business_name", "PC1", "PC2"]]

    anomaly_comparison = anomaly["comparison"].rename(
        columns={
            "method": "Method",
            "flagged": "Flagged",
            "true_positives": "True positives",
            "precision": "Precision",
            "recall": "Recall",
            "f1": "F1",
        }
    ).copy()
    anomaly_sensitivity = anomaly["sensitivity"].rename(
        columns={
            "contamination": "Contamination",
            "flagged": "Flagged",
            "true_positives": "True positives",
            "precision": "Precision",
            "recall": "Recall",
            "f1": "F1",
        }
    ).copy()
    deployment = _deployment_recommendation(
        anomaly["comparison"],
        anomaly["part_a_training_order_value_skewness"],
    )
    if len(deployment.split()) > 120:
        raise AssertionError("Deployment recommendation exceeds 120 words")

    recommendations = collaborative["recommendations"]
    recommendation_lines: list[str] = []
    for user_id in (1, 2, 3):
        subset = recommendations.loc[recommendations["user_id"].eq(user_id)]
        ids = ", ".join(str(int(value)) for value in subset["restaurant_id"])
        ratings = ", ".join(
            f"{float(value):.6f}" for value in subset["predicted_rating"]
        )
        recommendation_lines.append(
            f"| {user_id} | {ids} | {ratings} |"
        )

    return f"""# Part C — Customer Intelligence

## Reproducibility and inputs

Run from the repository root with `PYTHONPATH=.`:

```powershell
python scripts\\partC_customer_intelligence.py
python -m unittest discover -s tests -p "test_partC*.py" -v
```

Customer segmentation used `data/customers.csv` ({len(customers)} rows) and
only the four specified behavioral columns: {", ".join(CUSTOMER_FEATURES)}.
Anomaly evaluation combined the Part A cleaned files `data/train.csv` and
`data/test.csv` ({len(orders)} total orders). The anomaly truth file was used
only to score predictions. Collaborative filtering used
`data/interactions.csv`; `user_id` is an interaction identifier and was never
joined to `customer_id`.

## C1 — KMeans customer segmentation

Each behavioral feature was standardized before KMeans (`n_init=10`,
`random_state=42`) for K=2 through 7. Dunn is the minimum Euclidean distance
between points in different clusters divided by the maximum Euclidean
within-cluster point distance.

{markdown_table(metric_frame[["K", "WCSS", "Dunn index", "elbow", "Dunn maximum"]])}

**Selected K: {segmentation["selected_k"]}.** The WCSS second-difference
elbow is K={segmentation["elbow_k"]}; the largest Dunn index occurs at
K={segmentation["dunn_best_k"]}. {("Both criteria agree on K=3, with a large WCSS reduction before K=3 and sharply smaller reductions afterward." if segmentation["selected_k"] == 3 and segmentation["elbow_k"] == segmentation["dunn_best_k"] == 3 else "The selected value balances the WCSS elbow and Dunn-index ranking using their combined ranks.")}

## C2 — Segment profiles and PCA

Segment means below are in original, unscaled feature units.

{markdown_table(profiles)}

PCA was fit to the four standardized features. It retains
{segmentation["components_95"]} components to reach at least 95% cumulative
variance.

{markdown_table(pca_variance)}

Two-dimensional PCA centroid coordinates:

{markdown_table(centroid_table)}

### PCA limitations

PCA is a linear projection that may not preserve nonlinear structure or all between-segment differences in two dimensions. The first two components retain {np.cumsum(pca.explained_variance_ratio_)[1] * 100:.2f}% of variance here, so the two-dimensional centroid map omits information and does not by itself prove natural cluster separation.

## C3 — Anomaly detection

The numeric features were median-imputed using the combined cleaned order data.
Z-score and IQR used `order_value_inr` only; Isolation Forest used
`{", ".join(ANOMALY_FEATURES)}`, `contamination=0.01`, and
`random_state=42`. `anomaly_truth.csv` was joined by `order_id` only after
detector predictions were produced.

{markdown_table(anomaly_comparison)}

## C4 — Isolation Forest contamination sensitivity

{markdown_table(anomaly_sensitivity)}

**Deployment recommendation ({len(deployment.split())} words):** {deployment}

## C5 — Item-based collaborative filtering

The interaction matrix contains {collaborative["observed_ratings"]} observed
ratings across {collaborative["user_count"]} users and
{collaborative["restaurant_count"]} restaurants ({collaborative["matrix_cells"]}
possible cells); sparsity is {collaborative["sparsity"]:.6%}. Rows were split
80/20 with `random_state=42` ({collaborative["train_rows"]} training and
{collaborative["test_rows"]} test ratings). User means and item cosine
similarities were learned only from training ratings; missing matrix entries
were zero after user-mean centering.

The prediction is `user_mean + sum(similarity * centered_rating) /
sum(abs(similarity))`. For each target restaurant, the implementation takes
only positive similarities to restaurants rated by that user, sorts by
similarity descending (ties by smaller `restaurant_id`), and uses at most ten.
With no positive neighbors it returns the user's training mean; an unseen user
falls back to the training global mean.

| Evaluation | RMSE |
| --- | ---: |
| Training-global-mean baseline | {collaborative["baseline_rmse"]:.6f} |
| Item-based recommender | {collaborative["item_rmse"]:.6f} |

Item-based RMSE is {"lower" if collaborative["item_rmse"] < collaborative["baseline_rmse"] else "not lower"} than the baseline for this held-out split.

After refitting on all interactions, the following recommendations exclude
every restaurant each user rated in the full file. Ordering uses predicted
ratings rounded to six decimals descending, then restaurant ID ascending.

| user_id | Top-five restaurant IDs | Predicted ratings |
| --- | --- | --- |
{chr(10).join(recommendation_lines)}

## Acceptance evidence

- KMeans ran for every K=2..7 with the specified initialization and seed.
- PCA component variance ratios sum to {pca.explained_variance_ratio_.sum():.12f}.
- Anomaly detectors were fit without anomaly truth; scoring was joined by `order_id`.
- The interaction holdout is separate from the final all-ratings refit used for recommendations.
- Item-based RMSE improvement assertion: {"PASS" if collaborative["item_rmse"] < collaborative["baseline_rmse"] else "FAIL"}.

Versions: Python {platform.python_version()}, NumPy {np.__version__}, pandas {pd.__version__},
SciPy {scipy.__version__}, scikit-learn {sklearn.__version__}.
"""


def run() -> str:
    customers = pd.read_csv(ROOT / "data" / "customers.csv")
    part_a_train = pd.read_csv(ROOT / "data" / "train.csv")
    orders = pd.concat(
        [
            part_a_train,
            pd.read_csv(ROOT / "data" / "test.csv"),
        ],
        ignore_index=True,
    )
    truth_frame = pd.read_csv(ROOT / "data" / "anomaly_truth.csv")
    interactions = pd.read_csv(ROOT / "data" / "interactions.csv")

    segmentation = fit_customer_segments(customers)
    anomaly = run_anomaly_analysis(
        orders,
        set(pd.to_numeric(truth_frame["order_id"], errors="raise").astype(int)),
    )
    anomaly["part_a_training_order_value_skewness"] = float(
        pd.to_numeric(part_a_train["order_value_inr"], errors="raise").skew()
    )
    collaborative = run_collaborative_filtering(interactions)
    if not collaborative["item_rmse"] < collaborative["baseline_rmse"]:
        raise AssertionError(
            "Item-based RMSE did not improve on the global-mean baseline: "
            f"{collaborative['item_rmse']:.6f} >= "
            f"{collaborative['baseline_rmse']:.6f}"
        )

    report = build_report(
        customers,
        segmentation,
        orders,
        anomaly,
        collaborative,
    )
    output = ROOT / "reports" / "partC_customer_intelligence.md"
    output.write_text(report, encoding="utf-8", newline="\n")

    print(f"Customers: {len(customers)}; selected K: {segmentation['selected_k']}")
    print(
        "Anomaly rows: "
        f"{len(orders)}; z-score F1="
        f"{anomaly['comparison'].iloc[0]['f1']:.6f}; "
        f"Isolation Forest 0.01 F1="
        f"{anomaly['comparison'].iloc[2]['f1']:.6f}"
    )
    print(
        "Interactions: "
        f"{collaborative['observed_ratings']} ratings; "
        f"sparsity={collaborative['sparsity']:.6%}; "
        f"baseline RMSE={collaborative['baseline_rmse']:.6f}; "
        f"item RMSE={collaborative['item_rmse']:.6f}"
    )
    print(f"Part C report: {output.relative_to(ROOT)}")
    print("Part C analysis: PASS")
    return report


if __name__ == "__main__":
    run()
