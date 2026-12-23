"""Tests for shared validated CAD candidate generation."""
from __future__ import annotations

import json
import unittest

from tensorflow_core.cad_decoding import CAD_DECODE_SCHEDULE, generate_cad_candidates


VALID_CUBE = json.dumps({
    "operations": [
        {"kind": "cube", "size": [10, 12, 14], "center": True}
    ]
}, separators=(",", ":"))


class SequenceModel:
    def __init__(self, responses: list[str]):
        self.responses = list(responses)
        self.calls: list[dict] = []

    def generate(self, tokenizer, prompt, **kwargs):
        self.calls.append({"tokenizer": tokenizer, "prompt": prompt, **kwargs})
        if not self.responses:
            raise AssertionError("CAD decoder generated more candidates than expected.")
        return self.responses.pop(0), "stop"


class CadDecodingTests(unittest.TestCase):
    def test_retries_after_invalid_json_and_selects_first_valid_solid(self):
        model = SequenceModel(["not JSON", VALID_CUBE])
        result = generate_cad_candidates(model, object(), "Create a 10 by 12 by 14 mm cube.")

        self.assertTrue(result["solid_valid"])
        self.assertTrue(result["schema_valid"])
        self.assertEqual(result["selected_attempt"], 2)
        self.assertEqual(len(result["attempts"]), 2)
        self.assertEqual(len(model.calls), 2)
        self.assertEqual(model.calls[0]["temperature"], 0.0)
        self.assertEqual(model.calls[1]["temperature"], 0.15)
        retry_prompt = model.calls[1]["prompt"]
        self.assertIn("previous candidate was rejected", retry_prompt)
        self.assertIn("No JSON CAD plan was generated", retry_prompt)
        self.assertLess(retry_prompt.index("Correction:"), retry_prompt.rindex("\nResult:"))
        self.assertTrue(retry_prompt.rstrip().endswith("Result:"))
        self.assertEqual(result["plan"]["operations"][0]["size"], [10, 12, 14])

    def test_reports_later_reference_match_but_keeps_runtime_first_valid_solid(self):
        wrong_plan = {
            "operations": [
                {"kind": "cube", "size": [9, 12, 14], "center": True}
            ]
        }
        wrong = json.dumps(wrong_plan, separators=(",", ":"))
        expected = json.loads(VALID_CUBE)
        model = SequenceModel([wrong, VALID_CUBE])

        result = generate_cad_candidates(
            model,
            object(),
            "Create a 10 by 12 by 14 mm cube.",
            expected_plan=expected,
        )

        # The production worker would stop at attempt one, so the evaluator's
        # promotion score must remain tied to that candidate.
        self.assertTrue(result["solid_valid"])
        self.assertFalse(result["matches_reference_geometry"])
        self.assertEqual(result["selected_attempt"], 1)
        self.assertEqual(result["plan"], wrong_plan)
        # A later exact match is reported as diagnostic only.
        self.assertTrue(result["reference_match_found"])
        self.assertEqual(result["reference_match_attempt"], 2)
        self.assertTrue(result["attempts"][0]["solid_valid"])
        self.assertFalse(result["attempts"][0]["matches_reference_geometry"])
        self.assertTrue(result["attempts"][1]["matches_reference_geometry"])
        self.assertIn("does not match the exact reference geometry", model.calls[1]["prompt"])


    def test_stops_after_first_valid_solid(self):
        model = SequenceModel([VALID_CUBE, "not JSON", "not JSON"])
        result = generate_cad_candidates(model, object(), "Create a cube.")

        self.assertTrue(result["solid_valid"])
        self.assertEqual(result["selected_attempt"], 1)
        self.assertEqual(len(model.calls), 1)
        self.assertEqual(len(model.responses), 2)

    def test_returns_last_diagnostic_when_all_candidates_are_invalid(self):
        invalid = '{"operations":[]}'
        model = SequenceModel([invalid, "not JSON", invalid])
        result = generate_cad_candidates(model, object(), "Create a CAD part.")

        self.assertFalse(result["solid_valid"])
        self.assertFalse(result["schema_valid"])
        self.assertIsNone(result["selected_attempt"])
        self.assertEqual(len(result["attempts"]), len(CAD_DECODE_SCHEDULE))
        self.assertEqual(len(model.calls), len(CAD_DECODE_SCHEDULE))
        self.assertIn("operations", result["text"])


if __name__ == "__main__":
    unittest.main()
