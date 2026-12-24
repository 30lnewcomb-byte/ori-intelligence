import unittest

from tensorflow_core.mentor_distill import (
    collect_prompts,
    is_structured_response,
    normalize_prompt,
    parse_ollama_content,
    split_training_text,
)


class MentorDistillationTests(unittest.TestCase):
    def test_normalizes_prompt_whitespace_and_case(self):
        self.assertEqual(normalize_prompt("  Hello   ORI "), "hello ori")

    def test_splits_existing_training_format(self):
        self.assertEqual(
            split_training_text("User: hello Ori Ori: Hi there."),
            ("hello Ori", "Hi there."),
        )

    def test_structured_action_examples_are_not_rewritten_by_mentor(self):
        self.assertTrue(is_structured_response('{"tool":"get_vm_status"}'))
        self.assertFalse(is_structured_response("I will check the confirmed status."))

    def test_teacher_json_is_parsed_and_validated(self):
        self.assertEqual(
            parse_ollama_content('{"response":"A clear, useful answer."}'),
            "A clear, useful answer.",
        )

    def test_invalid_teacher_payload_is_rejected(self):
        with self.assertRaises(ValueError):
            parse_ollama_content('{"response":"  "}')
        with self.assertRaises(ValueError):
            parse_ollama_content('{"response":"<think>private</think>"}')
        with self.assertRaises(ValueError):
            parse_ollama_content('{"response":"{\\"tool\\":\\"invented_action\\"}"}')

    def test_prompt_collection_skips_eval_leakage_and_structured_actions(self):
        training = [
            {"text": "User: Explain a transformer. Ori: Existing answer."},
            {"text": 'User: Run diagnostics. Ori: {"tool":"run_diagnostics"}'},
            {"text": "User: Explain a transformer. Ori: Alternate answer."},
        ]
        extra = [
            {"prompt": "Explain a GPU."},
            {"prompt": "  EXPLAIN   A GPU.  "},
            {"prompt": "What is the validation set?"},
        ]
        evaluation = [{"prompt": "What is the validation set?"}]
        prompts, stats = collect_prompts(training, extra, evaluation)

        self.assertEqual(prompts, ["Explain a transformer.", "Explain a GPU."])
        self.assertEqual(stats["structured_examples_skipped"], 1)
        self.assertEqual(stats["evaluation_overlaps_skipped"], 1)
        self.assertEqual(stats["duplicate_prompts_skipped"], 2)


if __name__ == "__main__":
    unittest.main()
