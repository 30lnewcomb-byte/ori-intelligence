import unittest

from tensorflow_core.training_data_utils import (
    generation_output_diagnostics,
    generation_quality_improved,
    split_small_evaluation_rows,
)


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


class EvaluationModeSplitTests(unittest.TestCase):
    def test_defaults_unmarked_rows_to_language_and_separates_orchestration(self):
        language = {"prompt": "Explain recursion.", "expected": "A function calls itself."}
        tool = {
            "prompt": "Pause the printer.",
            "expected": '{"intent":"printer_pause"}',
            "evaluation_mode": "orchestration",
        }

        language_rows, orchestration_rows = split_small_evaluation_rows([language, tool])

        self.assertEqual(language_rows, [language])
        self.assertEqual(orchestration_rows, [tool])

    def test_rejects_unknown_evaluation_mode(self):
        with self.assertRaises(ValueError):
            split_small_evaluation_rows([
                {"prompt": "Question", "expected": "Answer", "evaluation_mode": "unknown"}
            ])

    def test_requires_at_least_one_language_example(self):
        with self.assertRaises(ValueError):
            split_small_evaluation_rows([
                {"prompt": "Action", "expected": "{}", "evaluation_mode": "orchestration"}
            ])


if __name__ == "__main__":
    unittest.main()
