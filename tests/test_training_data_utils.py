import unittest

from tensorflow_core.training_data_utils import filter_small_prompt_sets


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


if __name__ == "__main__":
    unittest.main()
