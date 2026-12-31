"""Pure helpers for preventing Ori Small training/evaluation prompt leakage."""
from __future__ import annotations

import math
import re
import unicodedata
from typing import Any


def normalize_prompt_key(value: str) -> str:
    """Canonicalize a prompt so punctuation/case variants cannot leak into evaluation."""
    normalized = unicodedata.normalize("NFKC", value).casefold()
    normalized = normalized.replace("’", "'").replace("'", "")
    return " ".join(re.findall(r"[^\W_]+", normalized, flags=re.UNICODE))


def extract_small_prompt(text: str) -> str | None:
    marker = " Ori:"
    split_at = text.find(marker)
    if split_at < 0:
        return None
    prefix = text[:split_at].strip()
    if not prefix.casefold().startswith("user:"):
        return None
    prompt = prefix[5:].strip()
    return prompt or None


def filter_small_prompt_sets(
    new_texts: list[str],
    replay_texts: list[str],
    evaluation_rows: list[dict[str, Any]],
) -> tuple[list[str], list[str], dict[str, int]]:
    """Remove exact prompt duplicates and any prompt present in held-out evaluation."""
    evaluation_keys = {
        normalize_prompt_key(row["prompt"])
        for row in evaluation_rows
        if isinstance(row.get("prompt"), str) and row["prompt"].strip()
    }
    stats = {
        "new_examples_removed_for_eval_overlap": 0,
        "new_examples_removed_for_duplicate_prompt": 0,
        "replay_examples_removed_for_eval_overlap": 0,
        "replay_examples_removed_for_duplicate_prompt": 0,
    }

    accepted_new: list[str] = []
    accepted_keys: set[str] = set()
    for text in new_texts:
        prompt = extract_small_prompt(text)
        if prompt is None:
            stats["new_examples_removed_for_duplicate_prompt"] += 1
            continue
        key = normalize_prompt_key(prompt)
        if key in evaluation_keys:
            stats["new_examples_removed_for_eval_overlap"] += 1
        elif key in accepted_keys:
            stats["new_examples_removed_for_duplicate_prompt"] += 1
        else:
            accepted_keys.add(key)
            accepted_new.append(text)

    accepted_replay: list[str] = []
    for text in replay_texts:
        prompt = extract_small_prompt(text)
        if prompt is None:
            stats["replay_examples_removed_for_duplicate_prompt"] += 1
            continue
        key = normalize_prompt_key(prompt)
        if key in evaluation_keys:
            stats["replay_examples_removed_for_eval_overlap"] += 1
        elif key in accepted_keys:
            stats["replay_examples_removed_for_duplicate_prompt"] += 1
        else:
            accepted_keys.add(key)
            accepted_replay.append(text)

    return accepted_new, accepted_replay, stats



def split_small_evaluation_rows(
    evaluation_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Separate language-model answers from outputs owned by tool orchestration.

    Tool/action rows remain in the held-out dataset, but must not score the
    standalone language model unless the evaluator also supplies tool schemas
    and tests the orchestration protocol.
    """
    language_rows: list[dict[str, Any]] = []
    orchestration_rows: list[dict[str, Any]] = []
    for index, row in enumerate(evaluation_rows):
        mode = row.get("evaluation_mode", "language")
        if mode == "language":
            language_rows.append(row)
        elif mode == "orchestration":
            orchestration_rows.append(row)
        else:
            raise ValueError(
                f"Evaluation row {index} has unsupported evaluation_mode {mode!r}."
            )
    if not language_rows:
        raise ValueError("Ori Small evaluation needs at least one language-mode example.")
    return language_rows, orchestration_rows


def generation_quality_improved(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
) -> bool:
    """Require a meaningful lexical gain without reducing readable outputs."""
    try:
        baseline_f1 = float(baseline["mean_word_f1"])
        candidate_f1 = float(candidate["mean_word_f1"])
        baseline_usable = float(baseline["usable_rate"])
        candidate_usable = float(candidate["usable_rate"])
    except (KeyError, TypeError, ValueError):
        return False

    metrics = (baseline_f1, candidate_f1, baseline_usable, candidate_usable)
    if not all(math.isfinite(value) for value in metrics):
        return False

    return (
        candidate_f1 >= max(0.08, baseline_f1 + 0.01)
        and candidate_usable >= max(0.5, baseline_usable)
    )


def validate_small_learning_rate(value: float) -> float:
    """Validate a conservative incremental learning rate for Ori Small."""
    try:
        rate = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("Ori Small learning rate must be a finite number.") from exc
    if not math.isfinite(rate) or not 1e-7 <= rate <= 5e-6:
        raise ValueError(
            "Ori Small learning rate must be between 1e-7 and 5e-6."
        )
    return rate


def balanced_replay_count(new_count: int, available_replay_count: int) -> int:
    """Use as much clean replay as available, capped at the new-example count."""
    if new_count < 0 or available_replay_count < 0:
        raise ValueError("example counts cannot be negative")
    return min(new_count, available_replay_count)



def oversample_mentor_texts(
    training_texts: list[str],
    mentor_texts: list[str],
    repeat_factor: int = 1,
) -> tuple[list[str], int]:
    """Repeat only validated mentor rows already present in the clean training set.

    A factor of 3 means each mentor row appears once in the original set plus
    two extra times. Unmatched rows and duplicate mentor rows are ignored.
    """
    if (
        isinstance(repeat_factor, bool)
        or not isinstance(repeat_factor, int)
        or not 1 <= repeat_factor <= 5
    ):
        raise ValueError("Mentor repeat factor must be an integer from 1 through 5.")

    available = set(training_texts)
    selected = list(dict.fromkeys(text for text in mentor_texts if text in available))
    extra = selected * (repeat_factor - 1)
    return list(training_texts) + extra, len(extra)
