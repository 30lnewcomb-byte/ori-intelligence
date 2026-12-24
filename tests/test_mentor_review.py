import json
import os
import unittest
from unittest.mock import patch

from tensorflow_core.mentor_review import review_candidate_outputs


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self):
        return json.dumps(self.payload).encode("utf-8")


class MentorReviewTests(unittest.TestCase):
    def setUp(self):
        self.details = [
            {
                "prompt": "What is 2 + 2?",
                "expected": "4",
                "generated": "five",
                "token_f1": 0.0,
                "usable": True,
                "finish_reason": "stop",
            },
            {
                "prompt": "What is 3 + 3?",
                "expected": "6",
                "generated": "6",
                "token_f1": 1.0,
                "usable": True,
                "finish_reason": "stop",
            },
            {
                "prompt": "Explain a loop.",
                "expected": "A loop repeats instructions.",
                "generated": "",
                "token_f1": 0.0,
                "usable": False,
                "finish_reason": "length",
            },
        ]

    def test_disabled_by_default_and_does_not_call_network(self):
        with patch.dict(os.environ, {}, clear=True):
            with patch("tensorflow_core.mentor_review.urlopen") as open_url:
                result = review_candidate_outputs(self.details)
        open_url.assert_not_called()
        self.assertFalse(result["enabled"])
        self.assertFalse(result["attempted"])

    def test_reviews_only_bounded_weakest_outputs(self):
        fake_payload = {
            "choices": [{"message": {"content": "The answer is incorrect; 4 is correct."}}]
        }
        env = {
            "ORI_MENTOR_ENABLED": "true",
            "ORI_MENTOR_BASE_URL": "https://mentor.example/v1",
            "ORI_MENTOR_API_KEY": "test-secret",
            "ORI_MENTOR_MAX_REVIEWS": "2",
        }
        with patch.dict(os.environ, env, clear=True):
            with patch(
                "tensorflow_core.mentor_review.urlopen",
                return_value=FakeResponse(fake_payload),
            ) as open_url:
                result = review_candidate_outputs(self.details)

        self.assertEqual(result["requested_reviews"], 2)
        self.assertEqual(result["completed_reviews"], 2)
        self.assertFalse(result["reviews"][0]["usable"])
        self.assertEqual(result["policy"], "advisory_only_not_added_to_training_data_and_does_not_affect_acceptance")
        self.assertEqual(open_url.call_count, 2)
        request = open_url.call_args_list[0].args[0]
        self.assertEqual(request.full_url, "https://mentor.example/v1/chat/completions")
        self.assertEqual(request.get_header("Authorization"), "Bearer test-secret")

    def test_missing_credentials_is_reported_without_network(self):
        with patch.dict(os.environ, {"ORI_MENTOR_ENABLED": "true"}, clear=True):
            with patch("tensorflow_core.mentor_review.urlopen") as open_url:
                result = review_candidate_outputs(self.details)
        open_url.assert_not_called()
        self.assertTrue(result["enabled"])
        self.assertFalse(result["attempted"])
        self.assertTrue(result["errors"])

    def test_service_failure_is_non_fatal_and_credentials_are_not_reported(self):
        env = {
            "ORI_MENTOR_ENABLED": "true",
            "ORI_MENTOR_BASE_URL": "https://mentor.example/v1",
            "ORI_MENTOR_API_KEY": "never-print-this",
            "ORI_MENTOR_MAX_REVIEWS": "1",
        }
        with patch.dict(os.environ, env, clear=True):
            with patch(
                "tensorflow_core.mentor_review.urlopen",
                side_effect=OSError("network down"),
            ):
                result = review_candidate_outputs(self.details)
        self.assertTrue(result["attempted"])
        self.assertEqual(result["completed_reviews"], 0)
        self.assertNotIn("never-print-this", json.dumps(result))


if __name__ == "__main__":
    unittest.main()
