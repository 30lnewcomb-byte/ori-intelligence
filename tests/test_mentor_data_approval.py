import unittest

from tensorflow_core.merge_mentor_data import (
    mentor_candidate_is_human_approved,
    merge_rows,
)


class MentorDataApprovalTests(unittest.TestCase):
    def test_unapproved_mentor_suggestions_are_never_merged(self):
        base = [{"input": "hello", "response": "Hi."}]
        mentor = [{
            "prompt": "Explain a tokenizer.",
            "answer": "A tokenizer splits text into tokens.",
            "mentor_rationale": "This is the suggested correction.",
        }]

        merged, summary = merge_rows(base, mentor)

        self.assertEqual(len(merged), 1)
        self.assertEqual(summary["mentor_added"], 0)
        self.assertEqual(summary["mentor_unapproved_or_incomplete"], 1)

    def test_approval_requires_reviewer_and_verification_notes(self):
        incomplete = {
            "human_approved": True,
            "prompt": "Explain a tokenizer.",
            "answer": "A tokenizer splits text into tokens.",
            "verified_by": "reviewer",
        }
        self.assertFalse(mentor_candidate_is_human_approved(incomplete))

        complete = {
            **incomplete,
            "verification_notes": "Checked against the tokenizer documentation.",
        }
        self.assertTrue(mentor_candidate_is_human_approved(complete))

    def test_only_verified_mentor_rows_are_merged_with_provenance(self):
        base = [{"input": "hello", "response": "Hi."}]
        mentor = [{
            "human_approved": True,
            "verified_by": "human reviewer",
            "verification_notes": "Independently checked for correctness.",
            "prompt": "What does a tokenizer do?",
            "answer": "It maps text into token IDs.",
            "mentor_rationale": "Clarifies the role of token IDs.",
        }]

        merged, summary = merge_rows(base, mentor)

        self.assertEqual(summary["mentor_added"], 1)
        self.assertEqual(merged[1]["source"], "human-approved-mentor")
        self.assertEqual(merged[1]["verified_by"], "human reviewer")
        self.assertEqual(
            merged[1]["verification_notes"],
            "Independently checked for correctness.",
        )

    def test_duplicate_verified_suggestion_is_not_added_twice(self):
        base = [{"input": "What does Ori Core do?", "response": "It classifies intent."}]
        mentor = [{
            "human_approved": True,
            "verified_by": "human reviewer",
            "verification_notes": "Checked.",
            "prompt": "What does Ori Core do?",
            "answer": "It classifies intent.",
        }]

        merged, summary = merge_rows(base, mentor)

        self.assertEqual(len(merged), 1)
        self.assertEqual(summary["mentor_added"], 0)
        self.assertEqual(summary["duplicates_skipped"], 1)


if __name__ == "__main__":
    unittest.main()
