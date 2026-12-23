import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.model import FIELDS, RATINGS, TARGET, inputs, split
from src.train import metrics, paired_gain


class BenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = pd.read_csv("satisfaction.csv")
        cls.cfg = json.loads(Path("configs/benchmark.json").read_text())

    def test_partition(self):
        train, test = split(self.data, self.cfg)
        self.assertFalse(set(train.CustomerID) & set(test.CustomerID))
        pd.testing.assert_frame_equal(pd.concat([train, test]).sort_index(), self.data)

    def test_duplicate_customers_rejected(self):
        with self.assertRaises(ValueError):
            split(pd.concat([self.data, self.data.head(1)]), self.cfg)

    def test_labels_and_identifiers_never_used(self):
        stripped = self.data.drop(columns=["CustomerID", TARGET, "FeedbackScore", "LoyaltyLevel"])
        for scenario in FIELDS:
            pd.testing.assert_frame_equal(inputs(self.data, scenario), inputs(stripped, scenario))

    def test_profile_does_not_require_ratings(self):
        pd.testing.assert_frame_equal(inputs(self.data, "profile"),
                                      inputs(self.data.drop(columns=RATINGS), "profile"))

    def test_invalid_inputs(self):
        for value in (np.nan, np.inf, 11, 0):
            with self.assertRaises(ValueError):
                inputs(self.data.head(2).assign(ServiceQuality=value), "combined")

    def test_error_units(self):
        result = metrics([20, 100], [30, 80])
        self.assertEqual((result["mae"], result["bias"], result["within_10"]), (15, -5, .5))

    def test_paired_gain_sign(self):
        y = np.arange(5)
        result = paired_gain(y, y + 4, y + 1, {"seed": 3, "bootstrap_samples": 50})
        self.assertEqual(list(result.values()), [3, 3, 3])
