import json
import unittest
from pathlib import Path

from tensorflow_core.training_data_utils import normalize_prompt_key


ROOT = Path(__file__).resolve().parents[1]
TRAINING_PATH = ROOT / "tensorflow_core/data/ori_small_greeting_training.jsonl"
EVALUATION_PATH = ROOT / "tensorflow_core/data/ori_eval_expanded.jsonl"
BUILD_SCRIPT_PATH = ROOT / "render-build.sh"


def read_jsonl(path: Path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def prompt_from_training_text(text: str) -> str:
    prefix, separator, _response = text.partition(" Ori:")
    if not separator or not prefix.startswith("User:"):
        raise AssertionError(f"Malformed Ori greeting training text: {text!r}")
    return normalize_prompt_key(prefix[len("User:"):])


class OriGreetingDatasetTests(unittest.TestCase):
    def test_training_set_has_varied_conversation_examples(self):
        rows = read_jsonl(TRAINING_PATH)
        self.assertGreaterEqual(len(rows), 40)
        self.assertTrue(all(row.get("category") == "conversation" for row in rows))
        prompts = [prompt_from_training_text(row["text"]) for row in rows]
        self.assertEqual(len(prompts), len(set(prompts)))
        self.assertTrue(any("good evening" in prompt for prompt in prompts))
        self.assertTrue(all(row["text"].count(" Ori:") == 1 for row in rows))

    def test_exact_evening_greeting_is_held_out(self):
        training_prompts = {
            prompt_from_training_text(row["text"])
            for row in read_jsonl(TRAINING_PATH)
        }
        greeting_eval = [
            row
            for row in read_jsonl(EVALUATION_PATH)
            if row.get("evaluation_group") == "greeting"
        ]
        self.assertGreaterEqual(len(greeting_eval), 20)
        evaluation_prompts = {
            normalize_prompt_key(row["prompt"])
            for row in greeting_eval
        }
        self.assertEqual(len(greeting_eval), len(evaluation_prompts))
        self.assertFalse(training_prompts.intersection(evaluation_prompts))
        target = next(
            row for row in greeting_eval
            if row["prompt"] == "Hi Ori, good evening"
        )
        self.assertTrue(target["expected"].startswith("Good evening!"))
        self.assertNotIn(
            normalize_prompt_key(target["prompt"]),
            training_prompts,
        )

    def test_render_build_includes_the_greeting_dataset(self):
        build_script = BUILD_SCRIPT_PATH.read_text(encoding="utf-8")
        self.assertIn(
            'cat tensorflow_core/data/ori_small_greeting_training.jsonl > "${SMALL_TRAINING_DATA}"',
            build_script,
        )

    def test_main_build_prioritizes_greetings_then_newest_curated_answers(self):
        build_script = BUILD_SCRIPT_PATH.read_text(encoding="utf-8")
        sources = [
            "ori_small_greeting_training.jsonl",
            "ori_small_curated_v4.jsonl",
            "ori_small_curated_v3.jsonl",
            "ori_small_curated_v2.jsonl",
            "ori_small_incremental.jsonl",
        ]
        positions = [build_script.index(source) for source in sources]
        self.assertEqual(positions, sorted(positions))


if __name__ == "__main__":
    unittest.main()
