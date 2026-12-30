import unittest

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


class RuntimeGreetingWiringTests(unittest.TestCase):
    def test_greeting_route_is_checked_before_tensorflow_readiness(self):
        from pathlib import Path
        import ast

        runtime_path = Path(__file__).resolve().parents[1] / "runtime.py"
        source = runtime_path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        chat = next(
            node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "chat"
        )
        greeting_call_line = next(
            node.lineno for node in ast.walk(chat)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "greeting_response_for"
        )
        readiness_check_line = next(
            node.lineno for node in ast.walk(chat)
            if isinstance(node, ast.If)
            and isinstance(node.test, ast.UnaryOp)
            and isinstance(node.test.op, ast.Not)
            and isinstance(node.test.operand, ast.Name)
            and node.test.operand.id == "_MODEL_DEPENDENCIES_READY"
        )
        self.assertLess(greeting_call_line, readiness_check_line)
        self.assertIn('"finish_reason": "greeting"', source)
        self.assertIn('"worker": "greeting-handler"', source)

    def test_runtime_keeps_normal_model_path_after_greeting_route(self):
        from pathlib import Path
        import ast

        runtime_path = Path(__file__).resolve().parents[1] / "runtime.py"
        source = runtime_path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        chat = next(
            node for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "chat"
        )
        source_after_greeting = source.split(
            'greeting = greeting_response_for(latest_user)', 1
        )[1]
        self.assertIn('raise HTTPException(status_code=503', source_after_greeting)
        self.assertIn('model.generate(', source_after_greeting)


if __name__ == "__main__":
    unittest.main()
