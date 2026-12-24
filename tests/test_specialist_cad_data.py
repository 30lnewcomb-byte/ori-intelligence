"""Regression tests for Ori 3D specialist training data and CAD validity."""

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

from tensorflow_core.cad_compiler import validate_cad_solid_plan
from tensorflow_core.cad_plan_validation import validate_cad_plan
from tensorflow_core.cad_training_data import (
    CAD_SYSTEM_PROMPT,
    cad_eval_examples,
    cad_examples,
    cad_task_prefix,
)


class SpecialistCadDataTests(unittest.TestCase):
    def test_training_data_is_large_and_prompt_varied(self):
        examples = cad_examples()
        prompts = [prompt for prompt, _ in examples]
        self.assertGreaterEqual(len(examples), 350)
        self.assertEqual(len(prompts), len(set(prompts)))

    def test_every_training_target_uses_the_validated_cad_language(self):
        for prompt, target in cad_examples():
            with self.subTest(prompt=prompt):
                plan = json.loads(target)
                validate_cad_plan(plan)
                validate_cad_solid_plan(plan)

    def test_3d_training_evaluation_and_runtime_share_json_instruction(self):
        expected = cad_task_prefix("Create a 20 mm cube.")
        self.assertTrue(expected.startswith("User: Create a 20 mm cube."))
        self.assertIn('"operations"', expected)
        self.assertIn('"size":[x,y,z]', expected)
        self.assertIn("preserve all numeric dimensions", expected)
        self.assertTrue(expected.endswith("Ori:"))
        self.assertIn("CAD schema:", expected)

        trainer = (ROOT / "tensorflow_core" / "train_specialists.py").read_text(encoding="utf-8")
        workers = (ROOT / "tensorflow_core" / "specialized_workers.py").read_text(encoding="utf-8")
        decoder = (ROOT / "tensorflow_core" / "cad_decoding.py").read_text(encoding="utf-8")
        self.assertIn("prefix_builder = cad_task_prefix if worker_id == \"ori-3d\" else None", trainer)
        self.assertIn('prefix = prefix_builder(prompt) if prefix_builder else f"User: {prompt.strip()} Ori:"', trainer)
        self.assertIn("generate_cad_candidates(", trainer)
        self.assertIn("generate_cad_candidates(", workers)
        self.assertIn('worker_prompt = f"User: {prompt.strip()} Ori:"', workers)
        self.assertIn("cad_task_prefix(prompt)", decoder)
        self.assertIn("compile_cad_plan(plan)", decoder)
        self.assertIn('"compiler_valid": compiler_valid', decoder)
        self.assertIn('result["compiler_valid"] and result["solid_valid"]', workers)
        self.assertIn("448 if worker.spec.worker_id == \"ori-3d\" else 160", workers)

    def test_3d_quality_gate_keeps_exact_reference_geometry_requirement(self):
        trainer = (ROOT / "tensorflow_core" / "train_specialists.py").read_text(encoding="utf-8")
        self.assertIn("generated_preview", trainer)
        self.assertIn("cad_quality_report.json", trainer)
        self.assertIn("matches_reference_geometry", trainer)
        self.assertIn('"compiler_source_generated": candidate["compiler_valid"]', trainer)
        self.assertIn('"solid_plan_validated": candidate["solid_valid"]', trainer)
        self.assertIn('"validation_scope"', trainer)
        self.assertIn('cad_quality["pass_rate"] < 0.70', trainer)
        self.assertIn("No worker weights were promoted", trainer)

    def test_specialists_start_from_pretrained_ori_small_checkpoint(self):
        trainer = (ROOT / "tensorflow_core" / "train_specialists.py").read_text(encoding="utf-8")
        build_script = (ROOT / "render-build.sh").read_text(encoding="utf-8")

        self.assertIn('--base-model-dir "${LM_DIR}"', build_script)
        self.assertIn('parser.add_argument("--base-model-dir"', trainer)
        self.assertIn("base_model.load_weights(weights_path)", trainer)
        self.assertIn("expand_worker_context", trainer)
        self.assertIn("initialized_from_pretrained_ori_small", trainer)
        self.assertNotIn('parser.add_argument("--tokenizer"', trainer)

    def test_training_and_runtime_use_the_same_limited_cad_retry_schedule(self):
        decoder = (ROOT / "tensorflow_core" / "cad_decoding.py").read_text(encoding="utf-8")
        trainer = (ROOT / "tensorflow_core" / "train_specialists.py").read_text(encoding="utf-8")
        workers = (ROOT / "tensorflow_core" / "specialized_workers.py").read_text(encoding="utf-8")

        self.assertIn("(0.0, 1)", decoder)
        self.assertIn("(0.15, 8)", decoder)
        self.assertIn("(0.30, 12)", decoder)
        self.assertIn("generate_cad_candidates(", trainer)
        self.assertIn("generate_cad_candidates(", workers)
        self.assertIn('cad_quality["pass_rate"] < 0.70', trainer)

    def test_3d_evaluation_emits_per_prompt_progress(self):
        trainer = (ROOT / "tensorflow_core" / "train_specialists.py").read_text(encoding="utf-8")
        self.assertIn("Ori 3D generation evaluation", trainer)
        self.assertIn("flush=True", trainer)

    def test_3d_specialist_expands_context_without_reinitializing_base_weights(self):
        trainer = (ROOT / "tensorflow_core" / "train_specialists.py").read_text(encoding="utf-8")
        model = (ROOT / "tensorflow_core" / "ori_model.py").read_text(encoding="utf-8")
        workers = (ROOT / "tensorflow_core" / "specialized_workers.py").read_text(encoding="utf-8")

        self.assertIn("CAD_WORKER_CONTEXT_LENGTH = 512", trainer)
        self.assertIn("worker_config = replace(base_config, context_length=target_context)", trainer)
        self.assertIn("expanded_weights[index] = source.copy()", trainer)
        self.assertIn("grown_positions[: source.shape[0]] = source", trainer)
        self.assertIn("grown_positions[source.shape[0] :] = source[-1]", trainer)
        self.assertIn('"context_length": config.context_length', trainer)
        self.assertIn("MAX_GENERATION_TOKENS = 512", model)
        self.assertIn("448 if worker.spec.worker_id == \"ori-3d\" else 160", workers)
        self.assertIn("training_batch_size = 4 if worker_id == \"ori-3d\" else 8", trainer)

    def test_specialist_training_never_truncates_structured_targets(self):
        trainer = (ROOT / "tensorflow_core" / "train_specialists.py").read_text(encoding="utf-8")
        self.assertIn("Never silently truncate a structured CAD target", trainer)
        self.assertIn("len(result_ids) > context - 1", trainer)
        self.assertIn("ids = prefix_ids + result_ids", trainer)

    def test_validation_split_keeps_identical_geometry_targets_together(self):
        trainer = (ROOT / "tensorflow_core" / "train_specialists.py").read_text(encoding="utf-8")
        self.assertIn("validation_split_strategy", trainer)
        self.assertIn("grouped_by_exact_target", trainer)
        self.assertIn('normalized_target = " ".join(target.split())', trainer)
        self.assertIn("target_groups.setdefault(normalized_target, []).append(index)", trainer)
        self.assertIn("Keep paraphrases of the same exact target together", trainer)

    def test_cad_specialist_uses_a_separate_higher_fine_tuning_rate(self):
        trainer = (ROOT / "tensorflow_core" / "train_specialists.py").read_text(encoding="utf-8")
        self.assertIn('learning_rate=2e-5', trainer)

    def test_cad_generation_does_not_penalize_required_repeated_json_tokens(self):
        model = (ROOT / "tensorflow_core" / "ori_model.py").read_text(encoding="utf-8")
        workers = (ROOT / "tensorflow_core" / "specialized_workers.py").read_text(encoding="utf-8")
        decoder = (ROOT / "tensorflow_core" / "cad_decoding.py").read_text(encoding="utf-8")

        self.assertIn("repetition_penalty: float = 1.08", model)
        self.assertIn("if repetition_penalty > 1.0 and recent_ids", model)
        self.assertIn("generate_cad_candidates(", workers)
        self.assertIn("repetition_penalty=1.0", decoder)

    def test_held_out_examples_are_separate_and_validate(self):
        training = cad_examples()
        training_prompts = {prompt for prompt, _ in training}
        training_targets = {
            json.dumps(json.loads(target), sort_keys=True, separators=(",", ":"))
            for _, target in training
        }
        evaluation = cad_eval_examples()
        self.assertGreaterEqual(len(evaluation), 8)
        for prompt, target in evaluation:
            with self.subTest(prompt=prompt):
                self.assertNotIn(prompt, training_prompts)
                normalized_target = json.dumps(
                    json.loads(target), sort_keys=True, separators=(",", ":")
                )
                self.assertNotIn(normalized_target, training_targets)
                plan = json.loads(target)
                validate_cad_plan(plan)
                validate_cad_solid_plan(plan)


if __name__ == "__main__":
    unittest.main()
