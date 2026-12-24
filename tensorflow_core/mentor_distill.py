"""Create supervised Ori Small examples with a local Ollama Mentor model.

This is a data-preparation tool only. It does not train or deploy model weights.
It defaults to localhost so prompts stay on the machine running Ollama.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

SYSTEM_PROMPT = """You are the local Mentor teacher creating supervised examples for Ori Small.

Facts about Ori:
- Ori is the platform and assistant identity; Qwen is only a supporting Mentor model.
- Ori Core and the server-side platform own identity, memory, tools, permissions, and orchestration.
- A language model must never claim that it ran a tool, changed a file, deployed code, checked a live service, or verified an external fact unless a real tool result is provided.
- Never invent tool names, tool-call JSON, permissions, private details, or facts about the user.
- For code requests, provide a complete, correct, concise implementation. Include essential validation and useful errors.
- For explanations, answer clearly and directly at an appropriate level.
- When information is missing, ask one focused question or state a clearly labeled assumption.
- Keep the response useful, natural, and specific. Avoid filler, fake confidence, and generic slogans.
- Do not reveal hidden reasoning. Return only the final answer.

Return a JSON object with exactly one string field named "response".
"""

FORBIDDEN_REASONING_MARKERS = ("<think>", "</think>", "chain of thought", "hidden reasoning")


def normalize_prompt(prompt: str) -> str:
    return " ".join(prompt.split()).casefold()


def split_training_text(text: str) -> tuple[str, str] | None:
    marker = " Ori:"
    split_at = text.find(marker)
    if split_at < 0:
        return None
    prefix = text[:split_at].strip()
    if not prefix.casefold().startswith("user:"):
        return None
    prompt = prefix[5:].strip()
    response = text[split_at + len(marker):].strip()
    if not prompt or not response:
        return None
    return prompt, response


def is_structured_response(response: str) -> bool:
    """Tool payloads and structured action plans stay hand-authored."""
    try:
        value = json.loads(response)
    except json.JSONDecodeError:
        return False
    return isinstance(value, (dict, list))


def collect_prompts(
    training_rows: list[dict[str, Any]],
    extra_rows: list[dict[str, Any]],
    evaluation_rows: list[dict[str, Any]],
) -> tuple[list[str], dict[str, int]]:
    evaluation_prompts = {
        normalize_prompt(row["prompt"])
        for row in evaluation_rows
        if isinstance(row.get("prompt"), str) and row["prompt"].strip()
    }
    prompts: list[str] = []
    seen: set[str] = set()
    stats = {
        "training_rows_seen": len(training_rows),
        "extra_prompt_rows_seen": len(extra_rows),
        "structured_examples_skipped": 0,
        "evaluation_overlaps_skipped": 0,
        "duplicate_prompts_skipped": 0,
        "invalid_rows_skipped": 0,
    }

    candidates: list[str] = []
    for row in training_rows:
        parsed = split_training_text(str(row.get("text", "")))
        if parsed is None:
            stats["invalid_rows_skipped"] += 1
            continue
        prompt, response = parsed
        if is_structured_response(response):
            stats["structured_examples_skipped"] += 1
            continue
        candidates.append(prompt)

    for row in extra_rows:
        prompt = row.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            stats["invalid_rows_skipped"] += 1
            continue
        candidates.append(prompt.strip())

    for prompt in candidates:
        key = normalize_prompt(prompt)
        if not key:
            stats["invalid_rows_skipped"] += 1
        elif key in evaluation_prompts:
            stats["evaluation_overlaps_skipped"] += 1
        elif key in seen:
            stats["duplicate_prompts_skipped"] += 1
        else:
            seen.add(key)
            prompts.append(prompt.strip())

    return prompts, stats


def parse_ollama_content(content: str) -> str:
    try:
        payload = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError("Mentor did not return the required JSON object.") from exc
    response = payload.get("response") if isinstance(payload, dict) else None
    if not isinstance(response, str):
        raise ValueError('Mentor JSON must contain a string field named "response".')
    return validate_teacher_response(response)


def validate_teacher_response(response: str) -> str:
    cleaned = response.replace("\r\n", "\n").strip()
    if not cleaned:
        raise ValueError("Mentor returned an empty response.")
    if len(cleaned) > 6000:
        raise ValueError("Mentor response exceeded the 6,000-character limit.")
    lowered = cleaned.casefold()
    if any(marker in lowered for marker in FORBIDDEN_REASONING_MARKERS):
        raise ValueError("Mentor response contains a reasoning marker.")
    if is_structured_response(cleaned):
        raise ValueError("Structured tool/action payloads must remain hand-authored.")
    if len(cleaned.split()) < 2 and len(cleaned) < 12:
        raise ValueError("Mentor response is too short to be a useful training target.")
    return cleaned


def call_ollama(
    host: str,
    model: str,
    prompt: str,
    timeout: int,
) -> str:
    request_body = {
        "model": model,
        "stream": False,
        "format": "json",
        "keep_alive": "10m",
        "options": {
            "temperature": 0.15,
            "top_p": 0.9,
            "num_predict": 512,
        },
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "Write one excellent assistant response for this user prompt. "
                    "Do not add a User: or Ori: prefix. Return only the required JSON object.\n\n"
                    f"User prompt:\n{prompt}"
                ),
            },
        ],
    }
    body = json.dumps(request_body).encode("utf-8")
    request = urllib.request.Request(
        host.rstrip("/") + "/api/chat",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        result = json.loads(response.read().decode("utf-8"))
    content = result.get("message", {}).get("content")
    if not isinstance(content, str):
        raise ValueError("Ollama response did not contain message.content.")
    return parse_ollama_content(content)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number} is not valid JSON.") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_number} must contain a JSON object.")
        rows.append(row)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Prepare Ori Small training data using a local Ollama Mentor."
    )
    parser.add_argument(
        "--host",
        default="http://127.0.0.1:11434",
        help="Local Ollama base URL (default: http://127.0.0.1:11434).",
    )
    parser.add_argument("--model", default="qwen3.5:4b")
    parser.add_argument(
        "--source-data",
        default="tensorflow_core/data/ori_small_incremental.jsonl",
    )
    parser.add_argument(
        "--extra-prompts",
        default="tensorflow_core/data/ori_small_teacher_prompts.jsonl",
    )
    parser.add_argument(
        "--evaluation-data",
        default="tensorflow_core/data/ori_eval_expanded.jsonl",
    )
    parser.add_argument(
        "--output",
        default="tensorflow_core/data/ori_small_teacher_distilled.jsonl",
    )
    parser.add_argument("--limit", type=int, default=0, help="Maximum new prompts; 0 means all.")
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.limit < 0 or args.timeout < 1 or args.retries < 0:
        parser.error("--limit and --retries must be non-negative; --timeout must be positive.")

    output_path = Path(args.output)
    if output_path.exists() and args.overwrite:
        output_path.unlink()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    training_rows = read_jsonl(Path(args.source_data))
    extra_rows = read_jsonl(Path(args.extra_prompts))
    evaluation_rows = read_jsonl(Path(args.evaluation_data))
    prompts, stats = collect_prompts(training_rows, extra_rows, evaluation_rows)

    if args.limit:
        prompts = prompts[:args.limit]
    already_written: set[str] = set()
    if output_path.exists():
        for row in read_jsonl(output_path):
            parsed = split_training_text(str(row.get("text", "")))
            if parsed:
                already_written.add(normalize_prompt(parsed[0]))

    pending = [prompt for prompt in prompts if normalize_prompt(prompt) not in already_written]
    failures: list[dict[str, str]] = []
    generated = 0

    with output_path.open("a", encoding="utf-8") as handle:
        for index, prompt in enumerate(pending, start=1):
            last_error: Exception | None = None
            for attempt in range(args.retries + 1):
                try:
                    answer = call_ollama(args.host, args.model, prompt, args.timeout)
                    row = {"text": f"User: {prompt} Ori: {answer}"}
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    handle.flush()
                    generated += 1
                    print(
                        f"Generated {index}/{len(pending)}: {prompt[:88]}",
                        flush=True,
                    )
                    last_error = None
                    break
                except (
                    urllib.error.URLError,
                    TimeoutError,
                    ValueError,
                    json.JSONDecodeError,
                ) as exc:
                    last_error = exc
                    if attempt < args.retries:
                        time.sleep(min(2 ** attempt, 8))
            if last_error is not None:
                failures.append({"prompt": prompt, "error": str(last_error)})
                print(f"Skipped after retries: {prompt[:88]} ({last_error})", file=sys.stderr)

    summary = {
        "model": args.model,
        "host": args.host,
        "generated_this_run": generated,
        "already_present": len(already_written),
        "pending": len(pending),
        "failed": len(failures),
        "output": str(output_path),
        **stats,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 2 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
