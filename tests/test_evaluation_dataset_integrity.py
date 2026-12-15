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
    return re.sub(r"\s+", " ", value).strip().casefold()


class EvaluationDatasetIntegrityTests(unittest.TestCase):
    def test_expanded_held_out_prompts_do_not_appear_in_training_data(self):
        training = read_jsonl(DATA / "ori_training_expanded.jsonl")
        held_out = read_jsonl(DATA / "ori_eval_expanded.jsonl")

        training_prompts = set()
        for row in training:
            if "text" in row:
                match = re.match(
                    r"^User:\\s*(.*?)\\s+Ori:", row["text"], flags=re.DOTALL
                )
                self.assertIsNotNone(
                    match, "text training rows must use the User/Ori chat format"
                )
                prompt = match.group(1)
            else:
                self.assertIn("input", row, "training row must contain text or input")
                prompt = row["input"]
            training_prompts.add(normalize_prompt(prompt))

        held_out_prompts = [normalize_prompt(row["prompt"]) for row in held_out]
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
