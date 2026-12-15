"""Guard the expanded Ori language-model evaluation set against prompt leakage."""

import json
import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tensorflow_core" / "data"


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def normalize_prompt(value: str) -> str:
    return re.sub(r"\\s+", " ", value).strip().casefold()


class EvaluationDatasetIntegrityTests(unittest.TestCase):
    def test_expanded_held_out_prompts_do_not_appear_in_training_data(self):
        training = read_jsonl(DATA / "ori_training_expanded.jsonl")
        held_out = read_jsonl(DATA / "ori_eval_expanded.jsonl")

        training_prompts = set()
        for index, row in enumerate(training):
            if "text" in row:
                self.assertIsInstance(row["text"], str, f"training row {index} text must be a string")
                match = re.match(
                    r"^User:\\s*(.*?)\\s+Ori:", row["text"], flags=re.DOTALL
                )
                self.assertIsNotNone(
                    match, "text training rows must use the User/Ori chat format"
                )
                prompt = match.group(1)
            else:
                self.assertIn("input", row, "training row must contain text or input")
                self.assertIsInstance(row["input"], str, f"training row {index} input must be a string")
                prompt = row["input"]

            normalized = normalize_prompt(prompt)
            self.assertTrue(normalized, f"training row {index} prompt must not be empty")
            training_prompts.add(normalized)

        self.assertTrue(training_prompts, "training data must contain user prompts")
        held_out_prompts = []
        for index, row in enumerate(held_out):
            self.assertIn("prompt", row, f"held-out row {index} must contain a prompt")
            self.assertIsInstance(row["prompt"], str, f"held-out row {index} prompt must be a string")
            normalized = normalize_prompt(row["prompt"])
            self.assertTrue(normalized, f"held-out row {index} prompt must not be empty")
            held_out_prompts.append(normalized)

        self.assertTrue(held_out_prompts, "held-out evaluation data must not be empty")
        self.assertEqual(
            len(held_out_prompts),
            len(set(held_out_prompts)),
            "held-out prompts must be unique",
        )
        overlap = training_prompts.intersection(held_out_prompts)
        self.assertEqual(
            overlap,
            set(),
            f"held-out prompts leaked into training data: {sorted(overlap)}",
        )


if __name__ == "__main__":
    unittest.main()
