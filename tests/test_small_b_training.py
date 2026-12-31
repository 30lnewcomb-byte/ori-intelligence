"""Safety tests for the isolated Ori Small B continuation trainer."""

import ast
import json
import tempfile
import unittest
from pathlib import Path

from tensorflow_core.fine_tune_small_b import (
    validate_base_checkpoint,
    validate_english_continuation,
)


class SmallBCheckpointValidationTests(unittest.TestCase):
    def _make_checkpoint(self, root: Path, layers: int = 5) -> Path:
        root.mkdir(parents=True, exist_ok=True)
        (root / "config.json").write_text(
            json.dumps({
                "num_layers": layers,
                "vocab_size": 512,
                "context_length": 256,
                "d_model": 192,
            }),
            encoding="utf-8",
        )
        (root / "ori_tokenizer.model").write_bytes(b"tokenizer")
        (root / "model.weights.h5").write_bytes(b"weights")
        return root

    def test_accepts_complete_five_layer_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = self._make_checkpoint(Path(temporary) / "small-b")
            config = validate_base_checkpoint(checkpoint)
            self.assertEqual(config["num_layers"], 5)
            self.assertEqual(config["d_model"], 192)

    def test_rejects_four_layer_small_a_checkpoint(self):
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = self._make_checkpoint(Path(temporary) / "small-a", layers=4)
            with self.assertRaisesRegex(ValueError, "five-layer"):
                validate_base_checkpoint(checkpoint)

    def test_rejects_missing_or_empty_checkpoint_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = self._make_checkpoint(Path(temporary) / "small-b")
            (checkpoint / "model.weights.h5").write_bytes(b"")
            with self.assertRaisesRegex(FileNotFoundError, "incomplete"):
                validate_base_checkpoint(checkpoint)

    def test_rejects_invalid_architecture_metadata(self):
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = self._make_checkpoint(Path(temporary) / "small-b")
            (checkpoint / "config.json").write_text(
                json.dumps({"num_layers": 5, "vocab_size": 0, "context_length": 256}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "vocabulary"):
                validate_base_checkpoint(checkpoint)


class SmallBEnglishRetentionTests(unittest.TestCase):
    def test_accepts_disabled_english_continuation(self):
        validate_english_continuation(0, 500_000)

    def test_accepts_one_or_two_bounded_english_epochs(self):
        validate_english_continuation(1, 500_000)
        validate_english_continuation(2, 100_000)

    def test_rejects_too_many_english_epochs(self):
        with self.assertRaisesRegex(ValueError, "0-2 epochs"):
            validate_english_continuation(3, 500_000)

    def test_rejects_unbounded_or_too_small_corpus_sizes(self):
        for count in (49_999, 500_001):
            with self.subTest(max_chars=count):
                with self.assertRaisesRegex(ValueError, "50,000 and 500,000"):
                    validate_english_continuation(1, count)


class SmallBTrainingIsolationTests(unittest.TestCase):
    def test_tensorflow_trainer_import_is_lazy(self):
        source = Path("tensorflow_core/fine_tune_small_b.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        top_level_imports = {
            node.module
            for node in tree.body
            if isinstance(node, ast.ImportFrom) and node.module
        }
        self.assertNotIn("fine_tune_existing", top_level_imports)
        self.assertNotIn("tensorflow", top_level_imports)

    def test_worker_build_uses_its_own_training_data_and_cache(self):
        build = Path("render-small-b-build.sh").read_text(encoding="utf-8")
        self.assertIn("ORI_SMALL_B_FINE_TUNE_REVISION", build)
        self.assertIn("tensorflow_core/fine_tune_small_b.py", build)
        self.assertIn("ori_small_incremental.jsonl", build)
        self.assertIn("ori_small_curated_v4.jsonl", build)
        self.assertIn("ori_small_greeting_training.jsonl", build)
        self.assertIn("ori_small_b_mentor_training.jsonl", build)
        self.assertIn("ori_small_b_mentor_eval.jsonl", build)
        self.assertIn("--mentor-training-data tensorflow_core/data/ori_small_b_mentor_training.jsonl", build)
        self.assertIn("--mentor-repeat-factor", build)
        self.assertIn("--english-epochs", build)
        self.assertIn("--english-max-chars", build)
        self.assertIn("export PYTHONUNBUFFERED=1", build)
        self.assertIn('SMALL_B_EVALUATION_DATA="$TRAIN_ROOT/ori-small-b-evaluation.jsonl"', build)
        self.assertIn('CACHE_DIR="${CACHE_ROOT}/ori-small-b-v1"', build)
        self.assertIn('MODEL_DIR="artifacts/ori-small-b"', build)
        self.assertIn('if [[ "$ACCEPTED" == "true" ]]', build)
        self.assertIn("keeping the previous checkpoint unchanged", build)

    def test_small_b_build_prioritizes_greetings_then_newest_curated_answers(self):
        build = Path("render-small-b-build.sh").read_text(encoding="utf-8")
        sources = [
            "ori_small_b_mentor_training.jsonl",
            "ori_small_greeting_training.jsonl",
            "ori_small_curated_v4.jsonl",
            "ori_small_curated_v3.jsonl",
            "ori_small_curated_v2.jsonl",
            "ori_small_incremental.jsonl",
        ]
        positions = [build.index(source) for source in sources]
        self.assertEqual(positions, sorted(positions))

    def test_small_b_trainer_marks_small_a_as_untouched(self):
        source = Path("tensorflow_core/fine_tune_small_b.py").read_text(encoding="utf-8")
        self.assertIn('"small_a_checkpoint_modified": False', source)
        self.assertIn("english_epochs=args.english_epochs", source)
        self.assertIn("english_max_chars=args.english_max_chars", source)
        self.assertIn("validate_english_continuation(args.english_epochs, args.english_max_chars)", source)
        self.assertIn("validate_base_checkpoint(base_dir)", source)
        self.assertIn("require_mentor_improvement=True", source)

    def test_main_build_preserves_small_checkpoint_after_rejection(self):
        build = Path("render-build.sh").read_text(encoding="utf-8")
        self.assertIn('small = report.get("small")', build)
        self.assertIn('if [[ "${SMALL_ACCEPTED}" == "true" ]]', build)
        self.assertIn("preserving the existing checkpoint unchanged", build)

    def test_small_b_mentor_dataset_is_unique_and_held_out(self):
        import json
        mentor_training_path = Path("tensorflow_core/data/ori_small_b_mentor_training.jsonl")
        mentor_eval_path = Path("tensorflow_core/data/ori_small_b_mentor_eval.jsonl")
        training = [json.loads(line) for line in mentor_training_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        evaluation = [json.loads(line) for line in mentor_eval_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        training_prompts = {row["input"].casefold().strip() for row in training}
        evaluation_prompts = {row["prompt"].casefold().strip() for row in evaluation}
        self.assertGreaterEqual(len(training), 120)
        self.assertGreaterEqual(len(evaluation), 32)
        self.assertEqual(len(training), len(training_prompts))
        self.assertEqual(len(evaluation), len(evaluation_prompts))
        self.assertFalse(training_prompts.intersection(evaluation_prompts))
        self.assertTrue(all(row.get("category") == "mentor_review" for row in training))
        self.assertTrue(all(row.get("evaluation_group") == "mentor" for row in evaluation))


    def test_small_b_generation_evaluation_uses_the_production_response_filter(self):
        source = Path("tensorflow_core/fine_tune_existing.py").read_text(encoding="utf-8")
        self.assertIn("response_looks_usable", source)
        self.assertIn("usable = response_looks_usable(generated)", source)



if __name__ == "__main__":
    unittest.main()
