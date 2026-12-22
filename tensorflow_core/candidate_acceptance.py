"""Promotion and evaluation-data safeguards for specialist training."""
from __future__ import annotations

import math
from typing import Any, Iterable


def candidate_improves_eval_loss(candidate_loss: float | None, baseline_loss: float | None) -> bool:
    """Return true only for finite, strictly lower held-out loss."""
    if candidate_loss is None or baseline_loss is None:
        return False
    if not math.isfinite(candidate_loss) or not math.isfinite(baseline_loss):
        return False
    return candidate_loss < baseline_loss


def finite_metric_or_none(value: Any) -> float | None:
    """Convert a numeric metric to strict-JSON-safe float or null."""
    if value is None:
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return parsed if math.isfinite(parsed) else None


def example_overlaps(
    training_pairs: Iterable[tuple[str, str]],
    evaluation_pairs: Iterable[tuple[str, str]],
) -> dict[str, list[str]]:
    """Find normalized prompt or target leakage between train and evaluation."""
    normalize = lambda value: " ".join(str(value).split()).casefold()
    training = list(training_pairs)
    evaluation = list(evaluation_pairs)
    train_prompts = {normalize(prompt) for prompt, _ in training}
    train_targets = {normalize(target) for _, target in training}
    eval_prompts = {normalize(prompt) for prompt, _ in evaluation}
    eval_targets = {normalize(target) for _, target in evaluation}
    return {
        "prompts": sorted(train_prompts & eval_prompts),
        "targets": sorted(train_targets & eval_targets),
    }
