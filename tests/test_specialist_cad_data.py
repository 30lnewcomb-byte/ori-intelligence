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
        self.assertIn("448 if worker.spec.worker_id == \"ori-3d\" else 160", workers)

    def test_held_out_evaluation_retries_valid_but_nonmatching_geometry(self):
        trainer = (ROOT / "tensorflow_core" / "train_specialists.py").read_text(encoding="utf-8")
        decoder = (ROOT / "tensorflow_core" / "cad_decoding.py").read_text(encoding="utf-8")

        self.assertIn("expected_plan=expected_plan", trainer)
        self.assertIn("reference_match = (", decoder)
        self.assertIn("Candidate is a valid solid but does not match the exact reference geometry.", decoder)
        self.assertIn("if solid_valid and expected_plan is None:", decoder)
        self.assertIn("if solid_valid and reference_match is True:", decoder)

    def test_3d_quality_gate_keeps_exact_reference_geometry_requirement(self):
        trainer = (ROOT / "tensorflow_core" / "train_specialists.py").read_text(encoding="utf-8")
        self.assertIn("generated_preview", trainer)
        self.assertIn("cad_quality_report.json", trainer)
        self.assertIn("matches_reference_geometry", trainer)
        self.assertIn('cad_quality["pass_rate"] >= 0.70', trainer)
        self.assertIn("previous_checkpoint_preserved_on_rejection", trainer)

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
        self.assertIn('cad_quality["pass_rate"] >= 0.70', trainer)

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



    def test_coder_eval_targets_do_not_overlap_training_targets(self):
        import ast

        trainer_path = ROOT / "tensorflow_core" / "train_specialists.py"
        tree = ast.parse(trainer_path.read_text(encoding="utf-8"))
        functions = {
            node.name: node
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
        }
        training_function = functions["coding_examples"]
        evaluation_function = functions["coding_eval_examples"]

        training_target_literals = {
            node.value
            for node in ast.walk(training_function)
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
        }
        evaluation_return = next(
            node for node in evaluation_function.body
            if isinstance(node, ast.Return)
        )
        evaluation_pairs = ast.literal_eval(evaluation_return.value)
        evaluation_targets = {target for _, target in evaluation_pairs}

        self.assertFalse(training_target_literals.intersection(evaluation_targets))

    def test_specialists_require_held_out_quality_improvement_before_promotion(self):
        trainer = (ROOT / "tensorflow_core" / "train_specialists.py").read_text(encoding="utf-8")
        self.assertIn("candidate_improves_eval_loss", trainer)
        self.assertIn("generation_quality_improved", trainer)
        self.assertIn('cad_quality["pass_rate"] >= 0.70', trainer)
        self.assertIn("previous_checkpoint_preserved_on_rejection", trainer)
        self.assertIn("candidate_dir", trainer)
        self.assertIn("candidate_eval_loss", trainer)

    def test_failed_3d_training_keeps_previous_cached_worker(self):
        build_script = (ROOT / "render-build.sh").read_text(encoding="utf-8")
        self.assertNotIn("rm -rf artifacts/ori-3d", build_script)
        self.assertIn(
            "Leaving any previously cached Ori 3D checkpoint untouched after rejection.",
            build_script,
        )


if __name__ == "__main__":
    unittest.main()
