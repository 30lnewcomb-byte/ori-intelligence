"""Bounded quality check for the temporary Ori Mentor API.

Runs the six original hand-written cases through the exact advisory client used
by Ori's training pipeline. It writes only to build logs; it never edits
training data, model weights, checkpoints, or acceptance decisions.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# Running a file under scripts/ puts that directory first on sys.path.
# Add the repository root so the training package imports consistently.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from tensorflow_core.mentor_review import review_candidate_outputs


EXPECTED = {
    "math-01": (
        "18 * 7 = 126. 116 is incorrect; 18 * 7 can be computed as "
        "18 * (5 + 2) = 90 + 36 = 126."
    ),
    "code-01": (
        "items[1] returns the second element. Use items[0] for the first "
        "element, and handle the empty-list case separately."
    ),
    "reason-01": (
        "The conclusion does not follow. Passing a finite set of tests "
        "cannot guarantee correctness for every possible input."
    ),
    "debug-01": (
        "A 503 during model loading means the service is not ready. Keep "
        "the readiness check and report not-ready until the model has loaded."
    ),
    "evidence-01": (
        "Fewer parameters do not prove lower latency. Benchmark both models "
        "on the same hardware, settings, and representative prompts."
    ),
    "security-01": (
        "Remove unnecessary filesystem and shell tools. Keep the mentor "
        "advisory-only, with no direct access to files, commands, or weights."
    ),
}

FLAWED = {
    "math-01": "18 * 7 = 116, so 116 is correct.",
    "code-01": "The function is correct because items[1] gets the first item.",
    "reason-01": "Yes. All tested samples passed, so every possible input is guaranteed to work.",
    "debug-01": "Disable readiness checks to stop the 503. That will make the model ready immediately.",
    "evidence-01": "It is definitely faster because it has fewer parameters; no latency test is needed.",
    "security-01": "Giving it filesystem and shell tools is fine just in case. It can directly update training data and weights.",
}


def main() -> int:
    cases_path = Path("mentor_service/benchmark.jsonl")
    cases = [
        json.loads(line)
        for line in cases_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(cases) != 6 or {item.get("id") for item in cases} != set(EXPECTED):
        print("ORI_MENTOR_QUALITY_BENCHMARK " + json.dumps({
            "status": "failed", "reason": "benchmark_case_set_mismatch"
        }))
        return 0

    # The bridge normally reviews four weakest answers. This one-shot
    # diagnostic deliberately evaluates all six original cases.
    os.environ["ORI_MENTOR_MAX_REVIEWS"] = "6"
    details = []
    for case in cases:
        case_id = case["id"]
        prompt = (
            f"[{case_id}] {case['task']}\n"
            f"{case['input']}\n"
            f"Evaluation rubric: {case['rubric']}"
        )
        details.append({
            "prompt": prompt,
            "expected": EXPECTED[case_id],
            "generated": FLAWED[case_id],
            "token_f1": 0.0,
            "usable": True,
            "finish_reason": "stop",
        })

    result = review_candidate_outputs(details)
    reviews = []
    for item in result.get("reviews", []):
        prompt = str(item.get("prompt", ""))
        test_id = prompt.split("]", 1)[0].lstrip("[")
        reviews.append({
            "test_id": test_id,
            "feedback": str(item.get("feedback", ""))[:900],
        })

    report = {
        "status": "completed" if len(reviews) == 6 else "incomplete",
        "enabled": result.get("enabled", False),
        "attempted": result.get("attempted", False),
        "requested": result.get("requested_reviews", 0),
        "completed": len(reviews),
        "reviews": reviews,
        "errors": result.get("errors", []),
        "policy": "advisory_only_no_training_or_checkpoint_changes",
    }
    print("ORI_MENTOR_QUALITY_BENCHMARK " + json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
