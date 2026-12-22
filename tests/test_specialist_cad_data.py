"""Regression tests for Ori 3D specialist training data and CAD validity."""

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

from tensorflow_core.cad_compiler import validate_cad_solid_plan
from tensorflow_core.cad_plan_validation import validate_cad_plan
from tensorflow_core.cad_training_data import cad_eval_examples, cad_examples


class SpecialistCadDataTests(unittest.TestCase):
    def test_training_data_is_large_and_prompt_varied(self):
        examples = cad_examples()
        prompts = [prompt for prompt, _ in examples]
        self.assertGreaterEqual(len(examples), 100)
        self.assertEqual(len(prompts), len(set(prompts)))

    def test_every_training_target_uses_the_validated_cad_language(self):
        for prompt, target in cad_examples():
            with self.subTest(prompt=prompt):
                plan = json.loads(target)
                validate_cad_plan(plan)
                validate_cad_solid_plan(plan)

    def test_3d_quality_gate_keeps_exact_reference_geometry_requirement(self):
        trainer = (ROOT / "tensorflow_core" / "train_specialists.py").read_text(encoding="utf-8")
        self.assertIn("generated_preview", trainer)
        self.assertIn("cad_quality_report.json", trainer)
        self.assertIn("matches_reference_geometry", trainer)
        self.assertIn('cad_quality["pass_rate"] < 0.70', trainer)
        self.assertIn("No worker weights were promoted", trainer)

    def test_held_out_examples_are_separate_and_validate(self):
        training_prompts = {prompt for prompt, _ in cad_examples()}
        evaluation = cad_eval_examples()
        self.assertGreaterEqual(len(evaluation), 8)
        for prompt, target in evaluation:
            with self.subTest(prompt=prompt):
                self.assertNotIn(prompt, training_prompts)
                plan = json.loads(target)
                validate_cad_plan(plan)
                validate_cad_solid_plan(plan)


if __name__ == "__main__":
    unittest.main()
