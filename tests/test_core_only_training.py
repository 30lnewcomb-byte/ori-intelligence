import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class CoreOnlyTrainingTests(unittest.TestCase):
    def test_fine_tune_script_exposes_mutually_exclusive_model_skips(self):
        script = (ROOT / "tensorflow_core" / "fine_tune_existing.py").read_text(encoding="utf-8")
        self.assertIn('parser.add_argument("--skip-core"', script)
        self.assertIn('parser.add_argument("--skip-small"', script)
        self.assertIn("if args.skip_core and args.skip_small:", script)
        self.assertIn("if not args.skip_small:", script)
        self.assertIn('"small_trained": not args.skip_small', script)

    def test_render_build_can_skip_small_without_replacing_its_checkpoint(self):
        script = (ROOT / "render-build.sh").read_text(encoding="utf-8")
        self.assertIn("ORI_FINE_TUNE_CORE_ONLY", script)
        self.assertIn("FINE_TUNE_EXTRA_ARGS+=(--skip-small)", script)
        self.assertIn('if [[ "${ORI_FINE_TUNE_CORE_ONLY:-false}" != "true" ]]; then', script)
        self.assertIn("Ori Small was intentionally left unchanged.", script)

    def test_core_training_and_evaluation_are_balanced_and_disjoint(self):
        data_dir = ROOT / "tensorflow_core" / "data"
        train_rows = [
            __import__("json").loads(line)
            for line in (data_dir / "ori_core_incremental.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        eval_rows = [
            __import__("json").loads(line)
            for line in (data_dir / "ori_core_eval_incremental.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        normalize = lambda value: " ".join(value.split()).casefold()
        train_prompts = {normalize(row["text"]) for row in train_rows}
        eval_prompts = {normalize(row["text"]) for row in eval_rows}
        self.assertEqual(len(train_rows), 126)
        self.assertEqual(len(eval_rows), 60)
        self.assertTrue(train_prompts.isdisjoint(eval_prompts))


if __name__ == "__main__":
    unittest.main()
