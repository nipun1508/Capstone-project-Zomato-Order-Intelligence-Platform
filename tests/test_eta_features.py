"""Focused tests for the reusable ETA feature transformer."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.features import (
    CATEGORICAL_FEATURES,
    ETA_FEATURES,
    NUMERIC_FEATURES,
    build_features,
)


class BuildFeaturesTests(unittest.TestCase):
    def test_feature_transform_uses_supplied_frequency_and_order_time_fields(self) -> None:
        orders = pd.DataFrame(
            {
                "order_id": [100001],
                "customer_id": [1],
                "restaurant_id": [1],
                "order_ts": ["2026-01-01 20:15"],
                "city": ["Bengaluru"],
                "items": [2],
                "order_value_inr": [500.0],
                "distance_km": [2.0],
                "prep_time_min": [18.0],
                "rider_load": [1],
                "weather": ["rain"],
                "payment_mode": ["upi"],
                "promo_used": [0],
                "delivery_time_min": [52.0],
                "cancelled": [0],
                "refund_issued": [0],
            }
        )

        result = build_features(orders, {1: 17})

        self.assertEqual(list(result.columns), list(ETA_FEATURES))
        self.assertEqual(result.loc[0, "restaurant_frequency"], 17)
        self.assertEqual(result.loc[0, "hour"], 20)
        self.assertEqual(result.loc[0, "peak_period"], "peak")
        self.assertEqual(result.loc[0, "distance_rain_km"], 2.0)
        self.assertEqual(result.loc[0, "distance_band"], "short")
        self.assertAlmostEqual(result.loc[0, "hour_sin"], np.sin(2 * np.pi * 20 / 24))
        self.assertNotIn("order_id", result.columns)
        self.assertNotIn("customer_id", result.columns)
        self.assertNotIn("restaurant_id", result.columns)
        self.assertNotIn("delivery_time_min", result.columns)
        self.assertNotIn("cancelled", result.columns)
        self.assertNotIn("refund_issued", result.columns)

    def test_unknown_restaurant_frequency_defaults_to_zero(self) -> None:
        order = pd.DataFrame(
            {
                "restaurant_id": [1],
                "order_ts": ["2026-01-01 10:00"],
                "city": ["Mumbai"],
                "items": [1],
                "order_value_inr": [200.0],
                "distance_km": [1.0],
                "prep_time_min": [12.0],
                "rider_load": [0],
                "weather": ["clear"],
                "payment_mode": ["card"],
                "promo_used": [0],
            }
        )
        result = build_features(order, {})
        self.assertEqual(result.loc[0, "restaurant_frequency"], 0.0)


if __name__ == "__main__":
    unittest.main()
