import math
import unittest

from tensorflow_core.candidate_acceptance import (
    candidate_improves_eval_loss,
    example_overlaps,
    finite_metric_or_none,
)


class CandidateAcceptanceTests(unittest.TestCase):
    def test_accepts_only_strictly_lower_finite_loss(self):
        self.assertTrue(candidate_improves_eval_loss(0.9, 1.0))
        self.assertFalse(candidate_improves_eval_loss(1.0, 1.0))
        self.assertFalse(candidate_improves_eval_loss(1.1, 1.0))

    def test_rejects_missing_or_non_finite_metrics(self):
        self.assertFalse(candidate_improves_eval_loss(None, 1.0))
        self.assertFalse(candidate_improves_eval_loss(0.9, None))
        self.assertFalse(candidate_improves_eval_loss(math.nan, 1.0))
        self.assertFalse(candidate_improves_eval_loss(0.9, math.inf))
        self.assertFalse(candidate_improves_eval_loss(math.inf, 1.0))

    def test_example_overlap_detects_prompts_and_targets(self):
        train = [("Write add", "def add(a, b): return a+b")]
        eval_rows = [(" write   ADD ", "def add(a, b): return a+b")]
        overlap = example_overlaps(train, eval_rows)
        self.assertEqual(overlap["prompts"], ["write add"])
        self.assertEqual(overlap["targets"], ["def add(a, b): return a+b"])

    def test_example_overlap_allows_distinct_held_out_examples(self):
        train = [("Write add", "def add(a, b): return a+b")]
        eval_rows = [("Write multiply", "def multiply(a, b): return a*b")]
        self.assertEqual(example_overlaps(train, eval_rows), {"prompts": [], "targets": []})

    def test_non_finite_metrics_are_json_safe_nulls(self):
        self.assertEqual(finite_metric_or_none(1.25), 1.25)
        self.assertIsNone(finite_metric_or_none(math.nan))
        self.assertIsNone(finite_metric_or_none(math.inf))
        self.assertIsNone(finite_metric_or_none(None))
        self.assertIsNone(finite_metric_or_none("not a metric"))


if __name__ == "__main__":
    unittest.main()
