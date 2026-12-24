"""Pure helpers for preventing Ori Small training/evaluation prompt leakage."""
from __future__ import annotations

from typing import Any


def normalize_prompt_key(value: str) -> str:
    return " ".join(value.split()).casefold()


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
