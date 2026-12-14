"""Lightweight, process-local inference profiling shared by the runtime and tests."""

from __future__ import annotations

from threading import Lock
from typing import Any

PROFILE_LOCK = Lock()
MODEL_PROFILE: dict[str, dict[str, float]] = {}


def record_model_profile(
    model_id: str,
    duration_ms: float,
    output_tokens: int = 0,
    success: bool = True,
) -> None:
    with PROFILE_LOCK:
        item = MODEL_PROFILE.setdefault(
            model_id,
            {"requests": 0.0, "errors": 0.0, "total_ms": 0.0, "max_ms": 0.0, "output_tokens": 0.0},
        )
        item["requests"] += 1
        item["errors"] += 0 if success else 1
        item["total_ms"] += max(0.0, duration_ms)
        item["max_ms"] = max(item["max_ms"], duration_ms)
        item["output_tokens"] += max(0, output_tokens)


def model_profile_snapshot() -> dict[str, Any]:
    with PROFILE_LOCK:
        result: dict[str, Any] = {}
        for model_id, item in MODEL_PROFILE.items():
            requests = item["requests"]
            total_ms = item["total_ms"]
            tokens = item["output_tokens"]
            result[model_id] = {
                "requests": int(requests),
                "errors": int(item["errors"]),
                "average_latency_ms": round(total_ms / requests, 2) if requests else 0,
                "max_latency_ms": round(item["max_ms"], 2),
                "output_tokens": int(tokens),
                "average_output_tokens_per_second": round(tokens / (total_ms / 1000), 2) if total_ms > 0 else 0,
            }
        return result
