"""Shared candidate-retry and validation path for Ori's structured CAD worker."""
from __future__ import annotations

from typing import Any

try:
    from cad_compiler import validate_cad_solid_plan
    from cad_plan_validation import validate_cad_plan
    from chat_protocol import extract_json_object
    from cad_training_data import cad_task_prefix
except ModuleNotFoundError:
    from tensorflow_core.cad_compiler import validate_cad_solid_plan
    from tensorflow_core.cad_plan_validation import validate_cad_plan
    from tensorflow_core.chat_protocol import extract_json_object
    from tensorflow_core.cad_training_data import cad_task_prefix


# Start deterministic, then allow two low-temperature alternatives. This gives
# the compact model a chance to escape a malformed greedy continuation without
# allowing open-ended or high-temperature output.
CAD_DECODE_SCHEDULE: tuple[tuple[float, int], ...] = (
    (0.0, 1),
    (0.15, 8),
    (0.30, 12),
)


def generate_cad_candidates(
    model: Any,
    tokenizer: Any,
    prompt: str,
    *,
    max_new_tokens: int = 448,
    expected_plan: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return the first solid runtime would use and optional reference diagnostics.

    Runtime inference returns the first schema-valid closed solid. When an
    expected_plan is supplied, evaluation keeps exploring the bounded retry
    schedule to report whether a later candidate could match the reference,
    but it never substitutes that later candidate for runtime-selected output.
    """
    worker_prompt = cad_task_prefix(prompt)
    attempts: list[dict[str, Any]] = []
    runtime_selected: dict[str, Any] | None = None
    reference_selected: dict[str, Any] | None = None
    last: dict[str, Any] | None = None
    previous_error: str | None = None

    for attempt_index, (temperature, top_k) in enumerate(CAD_DECODE_SCHEDULE, start=1):
        attempt_prompt = worker_prompt
        if previous_error is not None:
            correction = (
                "Correction: The previous candidate was rejected: "
                f"{previous_error}. Generate a fresh complete JSON object. "
                "Use exact field names, commas, colons, and three-number vectors; "
                "preserve every requested dimension and produce a closed solid."
            )
            # Keep the response boundary at the very end of the prompt. Adding
            # correction text after "Result:" teaches/asks the model to continue
            # the output with an instruction instead of the expected JSON plan.
            result_marker = "\nResult:"
            result_index = worker_prompt.rfind(result_marker)
            if result_index < 0:
                raise ValueError("CAD task prompt is missing its Result boundary.")
            attempt_prompt = (
                worker_prompt[:result_index]
                + "\n"
                + correction
                + worker_prompt[result_index:]
            )
        generated, finish_reason = model.generate(
            tokenizer,
            attempt_prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            repetition_penalty=1.0,
        )
        plan = extract_json_object(generated)
        error: str | None = None
        schema_valid = False
        solid_valid = False

        try:
            if plan is None:
                raise ValueError("No JSON CAD plan was generated.")
            validate_cad_plan(plan)
            schema_valid = True
            validate_cad_solid_plan(plan)
            solid_valid = True
        except (TypeError, ValueError) as exc:
            error = str(exc)

        reference_match = (
            plan == expected_plan
            if expected_plan is not None and isinstance(plan, dict)
            else None
        )
        if solid_valid and expected_plan is not None and not reference_match:
            error = "Candidate is a valid solid but does not match the exact reference geometry."

        record = {
            "attempt": attempt_index,
            "temperature": temperature,
            "top_k": top_k,
            "finish_reason": finish_reason,
            "schema_valid": schema_valid,
            "solid_valid": solid_valid,
            "matches_reference_geometry": reference_match,
            "error": error,
            "generated": generated,
            "plan": plan,
        }
        attempts.append({
            key: value
            for key, value in record.items()
            if key not in {"generated", "plan"}
        })
        last = record
        previous_error = error or "The candidate was not a closed, non-zero-volume solid."

        # This is the actual production behavior: the runtime returns the first
        # schema-valid, closed solid, even when no hidden reference is available.
        if solid_valid and runtime_selected is None:
            runtime_selected = record

        if solid_valid and expected_plan is None:
            break
        if solid_valid and reference_match is True:
            reference_selected = record
            break

    result = runtime_selected or last or {
        "attempt": 0,
        "finish_reason": "not_started",
        "generated": "",
        "plan": None,
        "schema_valid": False,
        "solid_valid": False,
        "error": "No CAD decoding attempt was executed.",
    }
    return {
        "text": result["generated"],
        "finish_reason": result["finish_reason"],
        "plan": result["plan"],
        "schema_valid": result["schema_valid"],
        "solid_valid": result["solid_valid"],
        "matches_reference_geometry": result.get("matches_reference_geometry"),
        "selected_attempt": runtime_selected["attempt"] if runtime_selected else None,
        "reference_match_found": reference_selected is not None,
        "reference_match_attempt": reference_selected["attempt"] if reference_selected else None,
        "attempts": attempts,
    }
