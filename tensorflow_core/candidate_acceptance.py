"""Promotion checks shared by specialist training jobs."""
from __future__ import annotations

import math


def candidate_improves_eval_loss(candidate_loss: float | None, baseline_loss: float | None) -> bool:
    """Return true only for finite, strictly lower held-out loss."""
    if candidate_loss is None or baseline_loss is None:
        return False
    if not math.isfinite(candidate_loss) or not math.isfinite(baseline_loss):
        return False
    return candidate_loss < baseline_loss
