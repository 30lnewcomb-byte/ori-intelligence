"""Shared candidate-retry and validation path for Ori's structured CAD worker."""
from __future__ import annotations

from typing import Any

try:
    from cad_compiler import compile_cad_plan, validate_cad_solid_plan
    from cad_plan_validation import validate_cad_plan
    from chat_protocol import extract_json_object
    from cad_training_data import cad_task_prefix
except ModuleNotFoundError:
    from tensorflow_core.cad_compiler import compile_cad_plan, validate_cad_solid_plan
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
) -> dict[str, Any]:
    """Generate candidates until one passes schema, source-compiler, and solid-plan validation.

    The same schedule is used by training evaluation and runtime inference.
    Reference matching remains an external evaluation-only check.
    """
    worker_prompt = cad_task_prefix(prompt)
    attempts: list[dict[str, Any]] = []
    selected: dict[str, Any] | None = None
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
            # Keep the learned Ori response boundary at the very end of the prompt.
            # Appending correction text after it would make the model continue the
            # answer with an instruction instead of the expected JSON plan.
            result_marker = "\nOri:"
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
        compiler_valid = False
        solid_valid = False

        try:
            if plan is None:
                raise ValueError("No JSON CAD plan was generated.")
            validate_cad_plan(plan)
            schema_valid = True
            source = compile_cad_plan(plan)
            if not isinstance(source, str) or not source.strip():
                raise ValueError("CAD compiler produced empty OpenSCAD source.")
            compiler_valid = True
            validate_cad_solid_plan(plan)
            solid_valid = True
        except (TypeError, ValueError) as exc:
            error = str(exc)

        record = {
            "attempt": attempt_index,
            "temperature": temperature,
            "top_k": top_k,
            "finish_reason": finish_reason,
            "schema_valid": schema_valid,
            "compiler_valid": compiler_valid,
            "solid_valid": solid_valid,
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
        if solid_valid:
            selected = record
            break

    result = selected or last or {
        "attempt": 0,
        "finish_reason": "not_started",
        "generated": "",
        "plan": None,
        "schema_valid": False,
        "compiler_valid": False,
        "solid_valid": False,
        "error": "No CAD decoding attempt was executed.",
    }
    return {
        "text": result["generated"],
        "finish_reason": result["finish_reason"],
        "plan": result["plan"],
        "schema_valid": result["schema_valid"],
        "compiler_valid": result["compiler_valid"],
        "solid_valid": result["solid_valid"],
        "selected_attempt": result["attempt"] if selected else None,
        "attempts": attempts,
    }
