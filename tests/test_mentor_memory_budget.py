import json
import unittest
from unittest.mock import patch

from mentor_service.client import review_candidate


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self):
        return json.dumps(self.payload).encode("utf-8")


class MentorMemoryBudgetTests(unittest.TestCase):
    def test_render_free_container_uses_smaller_qwen_quant_and_bounded_context(self):
        dockerfile = (
            __import__("pathlib").Path(__file__).resolve().parents[1]
            / "mentor_service"
            / "Dockerfile"
        ).read_text(encoding="utf-8")

        self.assertIn("Qwen3.5-0.8B-IQ2_S.gguf", dockerfile)
        self.assertNotIn("qwen3.5-0.8b-Q2_K.gguf", dockerfile)
        self.assertIn('"--ctx-size", "384"', dockerfile)
        self.assertIn('"--n-predict", "48"', dockerfile)
        self.assertIn('"--batch-size", "8"', dockerfile)
        self.assertIn('"--ubatch-size", "8"', dockerfile)
        self.assertIn('"--parallel", "1"', dockerfile)

    def test_standalone_mentor_client_caps_candidate_and_output(self):
        fake_payload = {
            "choices": [{"message": {"content": "Advisory feedback."}}]
        }
        candidate = {
            "prompt": "P" * 5000,
            "expected": "E" * 5000,
            "generated": "G" * 5000,
        }
        with patch(
            "mentor_service.client.urlopen",
            return_value=FakeResponse(fake_payload),
        ) as open_url:
            result = review_candidate(
                candidate,
                base_url="https://mentor.example/v1",
                api_key="test-secret",
            )

        self.assertEqual(result, "Advisory feedback.")
        request = open_url.call_args.args[0]
        payload = json.loads(request.data.decode("utf-8"))
        self.assertEqual(payload["max_tokens"], 48)
        self.assertEqual(payload["temperature"], 0.15)
        self.assertLessEqual(
            len(payload["messages"][1]["content"]),
            900,
        )


if __name__ == "__main__":
    unittest.main()
