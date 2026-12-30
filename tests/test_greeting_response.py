import unittest
from unittest.mock import patch

from tensorflow_core.greeting_response import greeting_response_for


class GreetingResponseTests(unittest.TestCase):
    def test_exact_evening_greeting(self):
        self.assertEqual(
            greeting_response_for("Hi Ori, good evening"),
            "Good evening! I'm here and ready to help. What would you like to work on tonight?",
        )

    def test_punctuation_and_case_variations(self):
        expected = greeting_response_for("Hi Ori, good evening")
        self.assertEqual(greeting_response_for("HI ORI GOOD EVENING!!!"), expected)
        self.assertEqual(greeting_response_for("Good evening, Ori."), expected)
        self.assertEqual(greeting_response_for("Hey Ori, good evening!"), expected)

    def test_handles_other_standalone_greetings(self):
        self.assertTrue(greeting_response_for("Good morning Ori").startswith("Good morning!"))
        self.assertTrue(greeting_response_for("Good afternoon!").startswith("Good afternoon!"))
        self.assertTrue(greeting_response_for("Hello Ori").startswith("Hello!"))

    def test_does_not_intercept_greetings_that_include_a_real_request(self):
        self.assertIsNone(
            greeting_response_for("Good evening, can you debug this Python error?")
        )
        self.assertIsNone(
            greeting_response_for("Hi Ori, good evening. Can you explain recursion?")
        )

    def test_does_not_intercept_unrelated_messages(self):
        self.assertIsNone(greeting_response_for("What is the weather?"))
        self.assertIsNone(greeting_response_for("Tell me about good evening greetings."))


class RuntimeGreetingRouteTests(unittest.TestCase):
    def test_greeting_works_before_tensorflow_runtime_is_ready(self):
        import runtime

        payload = runtime.ChatRequest(
            messages=[runtime.ChatMessage(role="user", content="Hi Ori, good evening")]
        )
        with patch.object(runtime, "_MODEL_DEPENDENCIES_READY", False):
            result = runtime.chat(payload)

        self.assertEqual(result["content"], greeting_response_for("Hi Ori, good evening"))
        self.assertEqual(result["model"], "ori-core")
        self.assertEqual(result["worker"], "greeting-handler")
        self.assertEqual(result["finish_reason"], "greeting")
        self.assertEqual(result["tool_calls"], [])

    def test_non_greeting_still_waits_for_normal_model_runtime(self):
        import runtime
        from fastapi import HTTPException

        payload = runtime.ChatRequest(
            messages=[runtime.ChatMessage(role="user", content="Explain recursion.")]
        )
        with patch.object(runtime, "_MODEL_DEPENDENCIES_READY", False):
            with self.assertRaises(HTTPException) as raised:
                runtime.chat(payload)
        self.assertEqual(raised.exception.status_code, 503)


if __name__ == "__main__":
    unittest.main()
