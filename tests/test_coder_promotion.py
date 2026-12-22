import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class CoderPromotionGateTests(unittest.TestCase):
    def test_coder_training_starts_from_compatible_cached_specialist(self):
        trainer = (ROOT / "tensorflow_core" / "train_specialists.py").read_text(encoding="utf-8")
        self.assertIn('worker_id == "ori-coder"', trainer)
        self.assertIn("same_config and same_tokenizer", trainer)
        self.assertIn('initialization_source = "cached-ori-coder"', trainer)
        self.assertIn("base_model.load_weights(previous_weights_path)", trainer)
        self.assertIn("base_model.set_weights(base_weights)", trainer)
        self.assertIn("falling back to Ori Small", trainer)

    def test_coder_checkpoint_is_restored_when_held_out_loss_regresses(self):
        trainer = (ROOT / "tensorflow_core" / "train_specialists.py").read_text(encoding="utf-8")
        self.assertIn("baseline_evaluation = float(model.evaluate", trainer)
        self.assertIn("candidate_improves_eval_loss(", trainer)
        self.assertIn("model.set_weights(initial_weights)", trainer)
        self.assertIn("Ori Coder candidate rejected; retaining the previous checkpoint.", trainer)
        self.assertIn('"candidate_promoted": candidate_promoted', trainer)
        self.assertIn('"held_out_loss_must_strictly_improve"', trainer)
        self.assertIn("overlaps = example_overlaps(pairs, eval_pairs)", trainer)
        self.assertIn("if overlaps[\"prompts\"] or overlaps[\"targets\"]:", trainer)
        self.assertIn("finite_metric_or_none(candidate_evaluation)", trainer)
        self.assertIn("finite_metric_or_none(baseline_evaluation)", trainer)


if __name__ == "__main__":
    unittest.main()
