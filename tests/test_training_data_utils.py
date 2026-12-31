import unittest

from tensorflow_core.training_data_utils import (
    balanced_replay_count,
    filter_small_prompt_sets,
    normalize_prompt_key,
    oversample_mentor_texts,
    validate_small_learning_rate,
)


class SmallPromptLeakageTests(unittest.TestCase):
    def test_filters_eval_prompts_and_duplicate_prompts_across_replay(self):
        new = [
            "User: Keep this new example Ori: A useful answer.",
            "User: Held out question Ori: This must not be trained.",
            "User: Keep this new example Ori: A conflicting answer.",
        ]
        replay = [
            "User: Keep this new example Ori: An old answer.",
            "User: Old replay example Ori: Another useful answer.",
            "User: Held out question Ori: Another leaked answer.",
        ]
        evaluation = [{"prompt": "  HELD OUT   QUESTION "}]

        filtered_new, filtered_replay, stats = filter_small_prompt_sets(
            new, replay, evaluation
        )

        self.assertEqual(filtered_new, [new[0]])
        self.assertEqual(filtered_replay, [replay[1]])
        self.assertEqual(stats["new_examples_removed_for_eval_overlap"], 1)
        self.assertEqual(stats["new_examples_removed_for_duplicate_prompt"], 1)
        self.assertEqual(stats["replay_examples_removed_for_eval_overlap"], 1)
        self.assertEqual(stats["replay_examples_removed_for_duplicate_prompt"], 1)

    def test_filters_held_out_prompts_with_punctuation_variants(self):
        new = [
            "User: Hey Ori Ori: Hello! What can I help with?",
            "User: Hi Ori, good morning Ori: Good morning! What are we working on?",
        ]
        replay = [
            "User: Hey, Ori! Ori: Hello! What can I help with?",
        ]
        evaluation = [{"prompt": "  HEY,   ORI! "}]

        filtered_new, filtered_replay, stats = filter_small_prompt_sets(
            new, replay, evaluation
        )

        self.assertEqual(filtered_new, [new[1]])
        self.assertEqual(filtered_replay, [])
        self.assertEqual(stats["new_examples_removed_for_eval_overlap"], 1)
        self.assertEqual(stats["replay_examples_removed_for_eval_overlap"], 1)

    def test_normalizes_unicode_and_apostrophe_variants(self):
        self.assertEqual(normalize_prompt_key("  HEY, Ori!  "), "hey ori")
        self.assertEqual(normalize_prompt_key("What’s   up?"), "whats up")


class MentorOversamplingTests(unittest.TestCase):
    def test_repeats_only_unique_mentor_rows_already_in_clean_training_data(self):
        general = "User: General Ori Ori: Answer."
        mentor_a = "User: Review A Ori: Verdict and teaching target."
        mentor_b = "User: Review B Ori: Another teaching target."
        expanded, extra_count = oversample_mentor_texts(
            [general, mentor_a, mentor_b],
            [mentor_a, mentor_a, mentor_b, "User: Not accepted Ori: Ignore."],
            repeat_factor=3,
        )
        self.assertEqual(
            expanded,
            [general, mentor_a, mentor_b, mentor_a, mentor_b, mentor_a, mentor_b],
        )
        self.assertEqual(extra_count, 4)

    def test_factor_one_preserves_the_original_training_set(self):
        original = ["User: One Ori: First.", "User: Two Ori: Second."]
        expanded, extra_count = oversample_mentor_texts(
            original, [original[0]], repeat_factor=1
        )
        self.assertEqual(expanded, original)
        self.assertEqual(extra_count, 0)

    def test_rejects_invalid_repeat_factors(self):
        for value in (0, 6, True, 1.5):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    oversample_mentor_texts([], [], repeat_factor=value)


class SmallLearningRateTests(unittest.TestCase):
    def test_accepts_conservative_learning_rates(self):
        self.assertEqual(validate_small_learning_rate(1e-6), 1e-6)
        self.assertEqual(validate_small_learning_rate(5e-6), 5e-6)
        self.assertEqual(validate_small_learning_rate(1e-7), 1e-7)

    def test_rejects_values_outside_the_safe_range(self):
        for value in (0, -1e-6, 5.1e-6, float("inf"), float("nan")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    validate_small_learning_rate(value)

    def test_rejects_non_numeric_values(self):
        with self.assertRaises(ValueError):
            validate_small_learning_rate("not-a-rate")



class BalancedReplayCountTests(unittest.TestCase):
    def test_uses_all_available_replay_when_less_than_new_examples(self):
        self.assertEqual(balanced_replay_count(352, 216), 216)

    def test_caps_replay_at_new_example_count(self):
        self.assertEqual(balanced_replay_count(80, 230), 80)

    def test_handles_empty_replay(self):
        self.assertEqual(balanced_replay_count(352, 0), 0)

    def test_rejects_negative_counts(self):
        with self.assertRaises(ValueError):
            balanced_replay_count(-1, 10)
        with self.assertRaises(ValueError):
            balanced_replay_count(10, -1)



if __name__ == "__main__":
    unittest.main()
