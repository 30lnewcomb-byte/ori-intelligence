import unittest

from tensorflow_core.training_data_utils import generation_quality_improved


class GenerationQualityGateTests(unittest.TestCase):
    def setUp(self):
        self.baseline = {
            "mean_word_f1": 0.04,
            "usable_rate": 0.82,
        }

    def test_requires_meaningful_f1_improvement(self):
        candidate = {
            "mean_word_f1": 0.049,
            "usable_rate": 0.82,
        }
        self.assertFalse(generation_quality_improved(self.baseline, candidate))

    def test_rejects_readability_regression(self):
        candidate = {
            "mean_word_f1": 0.09,
            "usable_rate": 0.81,
        }
        self.assertFalse(generation_quality_improved(self.baseline, candidate))

    def test_accepts_candidate_that_clears_both_thresholds(self):
        candidate = {
            "mean_word_f1": 0.09,
            "usable_rate": 0.83,
        }
        self.assertTrue(generation_quality_improved(self.baseline, candidate))

    def test_rejects_non_finite_metrics(self):
        candidate = {
            "mean_word_f1": float("nan"),
            "usable_rate": 0.9,
        }
        self.assertFalse(generation_quality_improved(self.baseline, candidate))


if __name__ == "__main__":
    unittest.main()
