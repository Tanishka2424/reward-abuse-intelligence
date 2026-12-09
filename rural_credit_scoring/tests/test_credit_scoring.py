import unittest

import numpy as np
import pandas as pd

from credit_scoring.data import (
    demo_name_for_borrower,
    generate_synthetic_data,
)
from credit_scoring.features import (
    FEATURE_COLUMNS,
    build_borrower_features,
)
from credit_scoring.model import feature_sensitivity, train_and_score


class CreditScoringTests(unittest.TestCase):
    def test_demo_names_are_deterministic_and_marked_as_fictional(self):
        self.assertEqual(demo_name_for_borrower("RB00015"), "Meera Demo 015")
        self.assertEqual(
            demo_name_for_borrower("RB00015"),
            demo_name_for_borrower("RB00015"),
        )
        with self.assertRaises(ValueError):
            demo_name_for_borrower("borrower-15")

    def test_synthetic_generation_is_reproducible_and_has_no_identity_fields(self):
        first = generate_synthetic_data(n_borrowers=300, seed=19)
        second = generate_synthetic_data(n_borrowers=300, seed=19)

        pd.testing.assert_frame_equal(first[0], second[0])
        pd.testing.assert_frame_equal(first[1], second[1])
        pd.testing.assert_frame_equal(first[2], second[2])
        self.assertEqual(set(first[2]["repaid"].unique()), {0, 1})
        self.assertEqual(
            set(first[0].columns),
            {"borrower_id", "date", "transaction_type", "amount"},
        )

    def test_features_aggregate_repayments_and_handle_zero_income_variance(self):
        transactions = pd.DataFrame(
            [
                ["RB00001", "2026-01-02", "income", 1000.0],
                ["RB00001", "2026-01-04", "withdrawal", 400.0],
                ["RB00001", "2026-02-02", "income", 1000.0],
                ["RB00001", "2026-02-05", "deposit", 100.0],
            ],
            columns=["borrower_id", "date", "transaction_type", "amount"],
        )
        history = pd.DataFrame(
            [
                ["RB00001", 100.0, 100.0, "on_time", 0],
                ["RB00001", 100.0, 50.0, "late", 5],
            ],
            columns=[
                "borrower_id",
                "scheduled_amount",
                "paid_amount",
                "status",
                "days_late",
            ],
        )

        features = build_borrower_features(transactions, history).iloc[0]
        self.assertEqual(features["income_consistency"], 1.0)
        self.assertEqual(features["on_time_repayment_rate"], 0.5)
        self.assertEqual(features["payment_coverage"], 0.75)
        self.assertEqual(features["average_days_late"], 2.5)
        self.assertTrue(np.isfinite(features[FEATURE_COLUMNS].to_numpy(dtype=float)).all())

    def test_model_scores_and_explanations_have_expected_ranges(self):
        transactions, history, outcomes = generate_synthetic_data(
            n_borrowers=300, seed=23
        )
        features = build_borrower_features(transactions, history)
        model, scores, metrics, medians = train_and_score(features, outcomes, seed=23)

        self.assertTrue(scores["credit_score"].between(300, 850).all())
        self.assertTrue(scores["repayment_likelihood"].between(0, 1).all())
        self.assertTrue(all(0 <= value <= 1 for value in metrics.values()))
        explanation = feature_sensitivity(model, features.iloc[0], medians)
        self.assertEqual(len(explanation), len(FEATURE_COLUMNS))
        self.assertTrue(np.isfinite(explanation["impact"]).all())


if __name__ == "__main__":
    unittest.main()
