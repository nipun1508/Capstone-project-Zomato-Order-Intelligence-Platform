"""Focused acceptance tests for Part C customer intelligence."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.partC_customer_intelligence import (
    CONTAMINATIONS,
    K_VALUES,
    ItemBasedRecommender,
    fit_customer_segments,
    run_anomaly_analysis,
    run_collaborative_filtering,
    score_anomaly_flags,
)

ROOT = Path(__file__).resolve().parents[1]


class PartCCustomerIntelligenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.customers = pd.read_csv(ROOT / "data" / "customers.csv")
        cls.orders = pd.concat(
            [
                pd.read_csv(ROOT / "data" / "train.csv"),
                pd.read_csv(ROOT / "data" / "test.csv"),
            ],
            ignore_index=True,
        )
        cls.truth_ids = set(
            pd.read_csv(ROOT / "data" / "anomaly_truth.csv")["order_id"].astype(int)
        )
        cls.interactions = pd.read_csv(ROOT / "data" / "interactions.csv")
        cls.segmentation = fit_customer_segments(cls.customers)
        cls.anomaly = run_anomaly_analysis(cls.orders, cls.truth_ids)
        cls.collaborative = run_collaborative_filtering(cls.interactions)

    def test_runs_all_required_k_and_selects_agreeing_diagnostics(self) -> None:
        metrics = self.segmentation["metrics"]
        self.assertEqual(tuple(metrics["K"]), K_VALUES)
        self.assertTrue(metrics["WCSS"].is_monotonic_decreasing)
        self.assertTrue((metrics["Dunn index"] > 0).all())
        self.assertEqual(self.segmentation["selected_k"], 3)
        self.assertEqual(self.segmentation["elbow_k"], 3)
        self.assertEqual(self.segmentation["dunn_best_k"], 3)

    def test_dunn_index_uses_min_inter_over_max_intra_distance(self) -> None:
        points = np.array([[0.0, 0.0], [1.0, 0.0], [5.0, 0.0], [6.0, 0.0]])
        labels = np.array([0, 0, 1, 1])
        from scripts.partC_customer_intelligence import dunn_index

        self.assertAlmostEqual(dunn_index(points, labels), 4.0)

    def test_pca_variance_ratios_sum_to_one_and_reach_95_percent(self) -> None:
        pca = self.segmentation["pca"]
        self.assertAlmostEqual(float(pca.explained_variance_ratio_.sum()), 1.0)
        self.assertGreaterEqual(
            float(np.cumsum(pca.explained_variance_ratio_)[
                self.segmentation["components_95"] - 1
            ]),
            0.95,
        )

    def test_anomaly_truth_is_scored_by_order_id(self) -> None:
        scored = score_anomaly_flags(
            pd.Series([10, 11, 12, 13]),
            np.array([True, True, False, False]),
            {10, 12},
        )
        self.assertEqual(scored["flagged"], 2)
        self.assertEqual(scored["true_positives"], 1)
        self.assertAlmostEqual(scored["precision"], 0.5)
        self.assertAlmostEqual(scored["recall"], 0.5)
        self.assertAlmostEqual(scored["f1"], 0.5)
        self.assertEqual(
            set(self.anomaly["sensitivity"]["contamination"]),
            set(CONTAMINATIONS),
        )
        self.assertEqual(self.anomaly["comparison"].iloc[0]["true_positives"], 120)

    def test_isolation_forest_contamination_outputs_are_deterministic(self) -> None:
        first = self.anomaly["sensitivity"].sort_values("contamination")
        second = run_anomaly_analysis(self.orders, self.truth_ids)["sensitivity"].sort_values(
            "contamination"
        )
        pd.testing.assert_frame_equal(first.reset_index(drop=True), second.reset_index(drop=True))

    def test_recommendations_exclude_rated_items_and_order_deterministically(self) -> None:
        recommendations = self.collaborative["recommendations"]
        full = self.interactions
        for user_id in (1, 2, 3):
            user_rows = recommendations.loc[recommendations["user_id"].eq(user_id)]
            self.assertEqual(len(user_rows), 5)
            seen = set(
                full.loc[full["user_id"].eq(user_id), "restaurant_id"].astype(int)
            )
            self.assertTrue(
                set(user_rows["restaurant_id"].astype(int)).isdisjoint(seen)
            )
            sort_values = [
                (-round(float(row.predicted_rating), 6), int(row.restaurant_id))
                for row in user_rows.itertuples()
            ]
            self.assertEqual(sort_values, sorted(sort_values))
        repeated = run_collaborative_filtering(self.interactions)["recommendations"]
        pd.testing.assert_frame_equal(recommendations, repeated)

    def test_user_mean_and_global_mean_fallbacks(self) -> None:
        training = pd.DataFrame(
            {
                "user_id": [1, 2],
                "restaurant_id": [1, 2],
                "rating": [4.0, 2.0],
            }
        )
        model = ItemBasedRecommender().fit(
            training,
            user_universe=[1, 2, 99],
            restaurant_universe=[1, 2, 3],
        )
        self.assertAlmostEqual(model.predict(1, 3), 4.0)
        self.assertAlmostEqual(model.predict(99, 3), 3.0)

    def test_item_based_rmse_improves_on_global_baseline(self) -> None:
        self.assertLess(
            self.collaborative["item_rmse"],
            self.collaborative["baseline_rmse"],
        )


if __name__ == "__main__":
    unittest.main()
