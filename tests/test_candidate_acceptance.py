import math
import unittest

from tensorflow_core.candidate_acceptance import candidate_improves_eval_loss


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


if __name__ == "__main__":
    unittest.main()
