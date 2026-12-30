import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tensorflow_core" / "data"


def read_rows(name):
    return [
        json.loads(line)
        for line in (DATA / name).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


class IncrementalTrainingDataTests(unittest.TestCase):
    def test_core_examples_cover_every_existing_label(self):
        rows = read_rows("ori_core_incremental.jsonl")
        labels = {row["label"] for row in rows}
        self.assertEqual(
            labels,
            {"conversation", "question", "coding", "planning", "troubleshooting", "creative"},
        )
        self.assertTrue(all(row["text"].strip() for row in rows))

    def test_core_evaluation_examples_are_held_out_and_balanced(self):
        training_rows = read_rows("ori_core_incremental.jsonl")
        evaluation_rows = read_rows("ori_core_eval_incremental.jsonl")
        training_prompts = {
            " ".join(row["text"].split()).casefold()
            for row in training_rows
        }
        evaluation_prompts = {
            " ".join(row["text"].split()).casefold()
            for row in evaluation_rows
        }
        self.assertEqual(len(evaluation_rows), 60)
        self.assertEqual(len(evaluation_prompts), len(evaluation_rows))
        self.assertTrue(training_prompts.isdisjoint(evaluation_prompts))
        labels = {row["label"] for row in evaluation_rows}
        self.assertEqual(
            labels,
            {"conversation", "question", "coding", "planning", "troubleshooting", "creative"},
        )
        self.assertEqual(
            {label: sum(row["label"] == label for row in evaluation_rows) for label in labels},
            {label: 10 for label in labels},
        )

    def test_core_incremental_training_is_balanced_across_six_labels(self):
        rows = read_rows("ori_core_incremental.jsonl")
        labels = {"conversation", "question", "coding", "planning", "troubleshooting", "creative"}
        self.assertEqual(len(rows), 126)
        self.assertEqual(
            {label: sum(row["label"] == label for row in rows) for label in labels},
            {label: 21 for label in labels},
        )

    def test_small_examples_use_the_existing_chat_format(self):
        rows = read_rows("ori_small_incremental.jsonl")
        self.assertGreaterEqual(len(rows), 24)
        self.assertTrue(all(" Ori:" in row["text"] for row in rows))

    def test_conversation_training_data_is_substantial_and_varied(self):
        rows = read_rows("ori_small_incremental.jsonl")
        conversations = [row for row in rows if row.get("category") == "conversation"]
        self.assertGreaterEqual(len(conversations), 60)
        self.assertTrue(all(len(row["text"].split(" Ori:", 1)[1].split()) >= 3 for row in conversations))

    def test_conversation_evaluation_is_held_out(self):
        training_rows = read_rows("ori_small_incremental.jsonl")
        evaluation_rows = read_rows("ori_eval_expanded.jsonl")
        training_prompts = {
            " ".join(row["text"].split(" Ori:", 1)[0].removeprefix("User:").split()).casefold()
            for row in training_rows
        }
        greeting_rows = [row for row in evaluation_rows if row.get("category") == "conversation"]
        evaluation_prompts = {" ".join(row["prompt"].split()).casefold() for row in greeting_rows}
        self.assertGreaterEqual(len(greeting_rows), 10)
        self.assertTrue(training_prompts.isdisjoint(evaluation_prompts))

    def test_small_incremental_examples_are_unique(self):
        rows = read_rows("ori_small_incremental.jsonl")
        normalized = [" ".join(row["text"].split()).casefold() for row in rows]
        self.assertEqual(len(normalized), len(set(normalized)))


    def test_general_training_covers_multiple_subjects(self):
        rows = read_rows("ori_small_incremental.jsonl")
        categories = {row.get("category") for row in rows}
        self.assertTrue({
            "math", "science", "humanities", "geography", "language",
            "writing", "study_skills", "reasoning", "digital_literacy",
            "everyday_reasoning", "creative",
        }.issubset(categories))

    def test_general_evaluation_is_held_out_and_covers_subjects(self):
        training_rows = read_rows("ori_small_incremental.jsonl")
        evaluation_rows = read_rows("ori_eval_expanded.jsonl")
        train_prompts = {
            " ".join(row["text"].split(" Ori:", 1)[0].removeprefix("User:").split()).casefold()
            for row in training_rows
        }
        evaluation_prompts = {
            " ".join(row["prompt"].split()).casefold()
            for row in evaluation_rows
            if row.get("category")
        }
        self.assertTrue(evaluation_prompts)
        self.assertTrue(train_prompts.isdisjoint(evaluation_prompts))
        categories = {row.get("category") for row in evaluation_rows}
        self.assertTrue({
            "math", "science", "humanities", "geography", "language",
            "writing", "study_skills", "reasoning", "digital_literacy",
            "everyday_reasoning", "creative",
        }.issubset(categories))

    def test_incremental_build_can_fine_tune_small_without_core(self):
        script = (ROOT / "render-build.sh").read_text(encoding="utf-8")
        self.assertIn("ORI_FINE_TUNE_SMALL_ONLY", script)
        self.assertIn("FINE_TUNE_EXTRA_ARGS+=(--skip-core)", script)
        self.assertIn("ORI_FINE_TUNE_CORE_ONLY", script)
        self.assertIn("FINE_TUNE_EXTRA_ARGS+=(--skip-small)", script)
        self.assertIn("Ori Small was intentionally left unchanged.", script)
        self.assertIn('SMALL_TRAINING_DATA="${CANDIDATE_ROOT}/ori-small-training.jsonl"', script)
        self.assertIn("cat tensorflow_core/data/ori_small_incremental.jsonl", script)
        self.assertIn("ori_small_curated_v2.jsonl", script)
        self.assertIn("hand-curated supervised examples", script)
        self.assertNotIn("teacher_distilled", script)
        self.assertIn('--small-data "${SMALL_TRAINING_DATA}"', script)


    def test_curated_small_examples_are_valid_and_held_out(self):
        rows = read_rows("ori_small_curated_v2.jsonl")
        evaluation_rows = read_rows("ori_eval_expanded.jsonl")
        self.assertGreaterEqual(len(rows), 40)
        self.assertTrue(all(" Ori:" in row["text"] for row in rows))
        self.assertTrue(all(len(row["text"].split(" Ori:", 1)[1].split()) >= 4 for row in rows))
        training_prompts = {
            " ".join(row["text"].split(" Ori:", 1)[0].removeprefix("User:").split()).casefold()
            for row in rows
        }
        evaluation_prompts = {
            " ".join(row["prompt"].split()).casefold()
            for row in evaluation_rows
        }
        self.assertEqual(len(training_prompts), len(rows))
        self.assertTrue(training_prompts.isdisjoint(evaluation_prompts))

    def test_incremental_script_reuses_weights_and_tokenizer(self):
        script = (
            ROOT / "tensorflow_core" / "fine_tune_existing.py"
        ).read_text(encoding="utf-8")
        self.assertIn("model.load_weights(required[2])", script)
        self.assertIn("OriTokenizer.load(required[1])", script)
        self.assertIn('"tokenizer_rebuilt": False', script)
        self.assertNotIn("SentencePieceTrainer", script)
        self.assertNotIn("train_tokenizer(", script)

    def test_candidate_is_promoted_only_when_evaluation_improves(self):
        script = (
            ROOT / "tensorflow_core" / "fine_tune_existing.py"
        ).read_text(encoding="utf-8")
        self.assertIn("candidate_loss < baseline_loss", script)
        self.assertIn("candidate_accuracy >= baseline_accuracy", script)


if __name__ == "__main__":
    unittest.main()
