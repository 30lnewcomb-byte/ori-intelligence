"""Train Ori's specialized TensorFlow workers.

The workers share Ori's English tokenizer but have separate weights and smaller
task-focused Transformer configurations.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import tensorflow as tf

try:
    # Direct script execution from the tensorflow_core directory.
    from ori_model import OriLMConfig, OriLanguageModel, OriTokenizer
    from cad_training_data import cad_examples, cad_eval_examples, cad_task_prefix
    from cad_decoding import CAD_DECODE_SCHEDULE, generate_cad_candidates
    from candidate_acceptance import (
        candidate_improves_eval_loss,
        example_overlaps,
        finite_metric_or_none,
    )
except ModuleNotFoundError:
    # Package import from the repository root (used by the regression tests).
    from tensorflow_core.ori_model import OriLMConfig, OriLanguageModel, OriTokenizer
    from tensorflow_core.cad_training_data import cad_examples, cad_eval_examples, cad_task_prefix
    from tensorflow_core.cad_decoding import CAD_DECODE_SCHEDULE, generate_cad_candidates
    from tensorflow_core.candidate_acceptance import (
        candidate_improves_eval_loss,
        example_overlaps,
        finite_metric_or_none,
    )


class MaskedCausalLoss(tf.keras.losses.Loss):
    def __init__(self, pad_id: int):
        super().__init__()
        self.pad_id = pad_id

    def call(self, y_true, y_pred):
        loss = tf.keras.losses.sparse_categorical_crossentropy(
            y_true, y_pred, from_logits=True
        )
        mask = tf.cast(tf.not_equal(y_true, self.pad_id), loss.dtype)
        return tf.reduce_sum(loss * mask) / tf.maximum(tf.reduce_sum(mask), 1.0)


def coding_examples() -> list[tuple[str, str]]:
    examples: list[tuple[str, str]] = []
    languages = {
        "python": {
            "add": "def add(a, b):\n    return a + b",
            "square": "def square(x):\n    return x * x",
            "max": "def find_max(values):\n    return max(values)",
            "reverse": "def reverse_text(text):\n    return text[::-1]",
            "count": "def count_items(items):\n    counts = {}\n    for item in items:\n        counts[item] = counts.get(item, 0) + 1\n    return counts",
            "evens": "def even_numbers(values):\n    return [value for value in values if value % 2 == 0]",
            "sum": "def total(values):\n    return sum(values)",
            "factorial": "def factorial(n):\n    if n <= 1:\n        return 1\n    return n * factorial(n - 1)",
            "fibonacci": "def fibonacci(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a",
        }
    }
    for language, funcs in languages.items():
        for name, code in funcs.items():
            examples.append((f"Write a small {language} function to {name}.", code))
            examples.append((f"Generate {language} code for a reusable {name} helper.", code))
            examples.append((f"Give me a concise {language} implementation of {name}.", code))

    extra = [
        ("Read JSON from a file in Python.", 'import json\n\nwith open("data.json", "r", encoding="utf-8") as file:\n    data = json.load(file)'),
        ("Write JSON to a file in Python.", 'import json\n\nwith open("data.json", "w", encoding="utf-8") as file:\n    json.dump(data, file, indent=2)'),
        ("Make a Python function that checks whether a string is empty.", 'def is_empty(text):\n    return not text.strip()'),
        ("Make a Python function that removes duplicates while preserving order.", 'def unique(values):\n    return list(dict.fromkeys(values))'),
        ("Make a Python function that converts Celsius to Fahrenheit.", 'def celsius_to_fahrenheit(celsius):\n    return celsius * 9 / 5 + 32'),
        ("Make a Python function that calculates the area of a circle.", 'import math\n\ndef circle_area(radius):\n    return math.pi * radius ** 2'),
        ("Write a JavaScript function that adds two numbers.", 'function add(a, b) {\n  return a + b;\n}'),
        ("Write a JavaScript function that reverses a string.", 'function reverseText(text) {\n  return [...text].reverse().join("");\n}'),
        ("Write a JavaScript function that filters even numbers.", 'function evenNumbers(values) {\n  return values.filter(value => value % 2 === 0);\n}'),
    ]

    extra.extend([
        # Practical application and debugging tasks, not only isolated toy
        # functions. Keep outputs small enough for the worker's 256-token context.
        ("Write a Python function that safely reads a JSON object and reports invalid JSON.", 'import json\n\ndef read_json(path):\n    try:\n        with open(path, "r", encoding="utf-8") as file:\n            return json.load(file)\n    except (OSError, json.JSONDecodeError) as exc:\n        raise ValueError(f"Could not read valid JSON from {path}") from exc'),
        ("Write a Python function that fetches a URL with a timeout and checks the HTTP status.", 'import requests\n\ndef fetch_json(url):\n    response = requests.get(url, timeout=10)\n    response.raise_for_status()\n    return response.json()'),
        ("Write a Python function to find a file recursively by name.", 'from pathlib import Path\n\ndef find_files(root, filename):\n    return list(Path(root).rglob(filename))'),
        ("Write a Python function that validates required dictionary keys.", 'def require_keys(data, keys):\n    missing = [key for key in keys if key not in data]\n    if missing:\n        raise ValueError(f"Missing required keys: {missing}")\n    return True'),
        ("Write a Python function that retries an operation a limited number of times.", 'import time\n\ndef retry(operation, attempts=3, delay=0.5):\n    if attempts < 1:\n        raise ValueError("attempts must be positive")\n    for attempt in range(attempts):\n        try:\n            return operation()\n        except Exception:\n            if attempt == attempts - 1:\n                raise\n            time.sleep(delay)'),
        ("Write a Python function to group records by a dictionary field.", 'from collections import defaultdict\n\ndef group_by(records, key):\n    groups = defaultdict(list)\n    for record in records:\n        groups[record[key]].append(record)\n    return dict(groups)'),
        ("Write a Python function that writes text atomically using a temporary file.", 'from pathlib import Path\n\ndef write_text_atomic(path, text):\n    target = Path(path)\n    temporary = target.with_name(target.name + ".tmp")\n    temporary.write_text(text, encoding="utf-8")\n    temporary.replace(target)'),
        ("Write a Python function to parse command line arguments with argparse.", 'import argparse\n\ndef parse_args():\n    parser = argparse.ArgumentParser()\n    parser.add_argument("--name", required=True)\n    parser.add_argument("--count", type=int, default=1)\n    return parser.parse_args()'),
        ("Write a Python unit test for a function that adds two numbers.", 'import unittest\n\nfrom app import add\n\nclass AddTests(unittest.TestCase):\n    def test_adds_integers(self):\n        self.assertEqual(add(2, 3), 5)\n\nif __name__ == "__main__":\n    unittest.main()'),
        ("Fix this Python bug: mutable default argument in a function that collects items.", 'def collect(item, items=None):\n    if items is None:\n        items = []\n    items.append(item)\n    return items'),
        ("Write a JavaScript async function that fetches JSON and handles errors.", 'async function fetchJson(url) {\n  const response = await fetch(url);\n  if (!response.ok) throw new Error(`HTTP ${response.status}`);\n  return response.json();\n}'),
        ("Write a JavaScript function that removes duplicate objects by id.", 'function uniqueById(items) {\n  const seen = new Set();\n  return items.filter(item => {\n    if (seen.has(item.id)) return false;\n    seen.add(item.id);\n    return true;\n  });\n}'),
        ("Write a TypeScript function with a typed result for safe division.", 'type DivideResult = { ok: true; value: number } | { ok: false; error: string };\n\nfunction divide(a: number, b: number): DivideResult {\n  if (b === 0) return { ok: false, error: "Division by zero" };\n  return { ok: true, value: a / b };\n}'),
        ("Write an HTML page with a semantic header, main area, and footer.", '<!doctype html>\n<html lang="en">\n<head>\n  <meta charset="utf-8">\n  <meta name="viewport" content="width=device-width, initial-scale=1">\n  <title>Example</title>\n</head>\n<body>\n  <header><h1>Example</h1></header>\n  <main><p>Main content.</p></main>\n  <footer>Footer</footer>\n</body>\n</html>'),
        ("Write CSS for a responsive two-column layout that becomes one column on small screens.", '.layout { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 1rem; }\n@media (max-width: 640px) {\n  .layout { grid-template-columns: 1fr; }\n}'),
        ("Write a JavaScript debounce helper.", 'function debounce(fn, delay = 250) {\n  let timer;\n  return (...args) => {\n    clearTimeout(timer);\n    timer = setTimeout(() => fn(...args), delay);\n  };\n}'),
        ("Write a Python function that returns a paginated slice and total count.", 'def paginate(items, page=1, page_size=20):\n    if page < 1 or page_size < 1:\n        raise ValueError("page and page_size must be positive")\n    start = (page - 1) * page_size\n    return {"items": items[start:start + page_size], "total": len(items), "page": page, "page_size": page_size}'),
        ("Explain and fix a Python KeyError when reading an optional config value.", 'def get_theme(config):\n    return config.get("theme", "system")'),
        ("Write a Python function that checks whether a path is a file before reading it.", 'from pathlib import Path\n\ndef read_text_file(path):\n    file_path = Path(path)\n    if not file_path.is_file():\n        raise FileNotFoundError(file_path)\n    return file_path.read_text(encoding="utf-8")'),
        ("Write a SQL query to return the five newest users.", 'SELECT id, name, created_at\nFROM users\nORDER BY created_at DESC\nLIMIT 5;'),
        ("Write a Git command sequence to create a feature branch and commit tracked changes.", 'git switch -c feature/my-change\ngit add -u\ngit commit -m "Describe the change"'),

    ])

    extra.extend([
        ("Write a Python dataclass for a task with an id, title, and completed flag.", 'from dataclasses import dataclass\n\n@dataclass\nclass Task:\n    id: int\n    title: str\n    completed: bool = False'),
        ("Write a Python function that validates a positive integer.", 'def positive_int(value):\n    number = int(value)\n    if number <= 0:\n        raise ValueError("value must be positive")\n    return number'),
        ("Write a Python function that reads CSV rows as dictionaries.", 'import csv\n\ndef read_csv_rows(path):\n    with open(path, newline="", encoding="utf-8") as file:\n        return list(csv.DictReader(file))'),
        ("Write a Python function that logs an exception and re-raises it.", 'import logging\n\ndef run_job(job):\n    try:\n        return job()\n    except Exception:\n        logging.exception("Job failed")\n        raise'),
        ("Write a JavaScript function that runs two async operations concurrently.", 'async function loadBoth(first, second) {\n  return Promise.all([first(), second()]);\n}'),
        ("Write a TypeScript generic type for a paginated response.", 'type Page<T> = { data: T[]; nextCursor?: string };'),
        ("Write SQL to join orders to customers and return customer names with order ids.", 'SELECT customers.name, orders.id AS order_id\nFROM orders\nJOIN customers ON customers.id = orders.customer_id;'),
        ("Write CSS for a visible keyboard focus outline.", ':focus-visible {\n  outline: 3px solid currentColor;\n  outline-offset: 3px;\n}'),
        ("Write a Python function that safely gets a nested dictionary value.", 'def nested_get(data, keys, default=None):\n    current = data\n    for key in keys:\n        if not isinstance(current, dict) or key not in current:\n            return default\n        current = current[key]\n    return current'),
    ])

    examples.extend(extra)
    return examples



def coding_eval_examples() -> list[tuple[str, str]]:
    """Independent prompts used only to measure the trained coding worker."""
    return [
        ("Write a Python function that returns the first repeated value, or None.", 'def first_repeated(values):\n    seen = set()\n    for value in values:\n        if value in seen:\n            return value\n        seen.add(value)\n    return None'),
        ("Write a Python function that safely converts a value to an integer.", 'def to_int(value, default=None):\n    try:\n        return int(value)\n    except (TypeError, ValueError):\n        return default'),
        ("Write a JavaScript function that sorts numbers ascending without mutating the input.", 'function sortedNumbers(values) {\n  return [...values].sort((a, b) => a - b);\n}'),
        ("Write a TypeScript interface for a user with id, email, and optional display name.", 'interface User {\n  id: string;\n  email: string;\n  displayName?: string;\n}'),
        ("Write CSS that visually hides content but keeps it accessible to screen readers.", '.visually-hidden {\n  position: absolute;\n  width: 1px;\n  height: 1px;\n  padding: 0;\n  margin: -1px;\n  overflow: hidden;\n  clip: rect(0, 0, 0, 0);\n  white-space: nowrap;\n  border: 0;\n}'),
        ("Write a Python function that merges two dictionaries with the second taking precedence.", 'def merge_settings(defaults, overrides):\n    return {**defaults, **overrides}'),
        ("Write a Python unit test that checks a function raises ValueError for invalid input.", 'import pytest\n\ndef test_rejects_invalid_input():\n    with pytest.raises(ValueError):\n        parse_count("not-a-number")'),
        ("Write a SQL query that returns the average order total per customer, sorted from highest to lowest.", 'SELECT customer_id, AVG(total_amount) AS average_order_total\nFROM orders\nGROUP BY customer_id\nORDER BY average_order_total DESC;'),
        ("Write a JavaScript function that safely reads a nested property with a fallback.", 'function getCity(user) {\n  return user?.address?.city ?? "Unknown";\n}'),
        ("Write a Python function that streams a large text file line by line.", 'def nonempty_lines(path):\n    with open(path, "r", encoding="utf-8") as file:\n        for line in file:\n            if line.strip():\n                yield line.rstrip("\\n")'),
        ("Write a TypeScript generic type for a paginated list.", 'type Page<T> = { items: T[]; total: number; nextCursor?: string };'),
        ("Write JavaScript that runs two async operations concurrently and returns only successful results.", 'async function collectSuccessful(first, second) {\n  const results = await Promise.allSettled([first(), second()]);\n  return results.filter(result => result.status === "fulfilled").map(result => result.value);\n}'),
        ("Write SQL that returns customers even when they have no orders.", 'SELECT customers.id, orders.id AS order_id\nFROM customers\nLEFT JOIN orders ON orders.customer_id = customers.id;'),
        ("Write CSS that adds a visible focus style for keyboard users.", ':focus-visible { outline: 2px solid currentColor; outline-offset: 2px; }'),
        ("Write a Python function that checks a value is a non-empty list.", 'def is_nonempty_list(value):\n    return isinstance(value, list) and len(value) > 0'),
        ("Write a JavaScript function that safely parses an integer with a fallback.", 'function parseInteger(value, fallback = 0) {\n  const result = Number.parseInt(value, 10);\n  return Number.isNaN(result) ? fallback : result;\n}'),
        ("Write a TypeScript discriminated union for loading, success, and error states.", 'type State<T> =\n  | { status: "loading" }\n  | { status: "success"; data: T }\n  | { status: "error"; message: string };'),
        ("Write a Python context manager that opens a UTF-8 text file.", 'from contextlib import contextmanager\n\n@contextmanager\ndef open_text(path):\n    file = open(path, "r", encoding="utf-8")\n    try:\n        yield file\n    finally:\n        file.close()'),

    ]

def evaluate_cad_generation(
    model: OriLanguageModel,
    tokenizer: OriTokenizer,
    eval_pairs: list[tuple[str, str]],
) -> dict:
    """Measure whether the runtime's selected CAD candidate matches exact reference geometry."""
    details = []
    for index, (prompt, expected_json) in enumerate(eval_pairs, start=1):
        print(
            f"Ori 3D generation evaluation {index}/{len(eval_pairs)}...",
            flush=True,
        )
        candidate = generate_cad_candidates(
            model,
            tokenizer,
            prompt,
            max_new_tokens=448,
        )
        plan = candidate["plan"]
        expected_plan = json.loads(expected_json)
        geometry_match = bool(
            candidate["solid_valid"]
            and isinstance(plan, dict)
            and plan == expected_plan
        )
        error = None
        if not candidate["schema_valid"]:
            error = "No schema-valid JSON CAD plan was generated."
        elif not candidate["solid_valid"]:
            failed_attempts = [
                item["error"] for item in candidate["attempts"] if item.get("error")
            ]
            error = failed_attempts[-1] if failed_attempts else "No valid solid was generated."
        elif not geometry_match:
            error = "Generated plan does not match the requested reference geometry."

        details.append({
            "prompt": prompt,
            "valid": geometry_match,
            "compiled": candidate["schema_valid"],
            "closed_nonzero_volume_solid": candidate["solid_valid"],
            "matches_reference_geometry": geometry_match,
            "error": error,
            "finish_reason": candidate["finish_reason"],
            "selected_attempt": candidate["selected_attempt"],
            "attempts": candidate["attempts"],
            "generated_preview": candidate["text"][:400],
            "parsed_plan_preview": (
                json.dumps(plan, ensure_ascii=False)[:1200]
                if plan is not None else None
            ),
        })
    passed = sum(1 for item in details if item["valid"])
    return {
        "examples": len(details),
        "valid_plans": passed,
        "pass_rate": passed / len(details) if details else 0.0,
        "details": details,
        "decoding_schedule": [
            {"temperature": temperature, "top_k": top_k}
            for temperature, top_k in CAD_DECODE_SCHEDULE
        ],
    }


def make_arrays(
    pairs: list[tuple[str, str]],
    tokenizer: OriTokenizer,
    context: int,
    prefix_builder=None,
) -> tuple[np.ndarray, np.ndarray]:
    xs: list[list[int]] = []
    ys: list[list[int]] = []
    pad = tokenizer.vocab["<pad>"]

    for prompt, result in pairs:
        prefix = prefix_builder(prompt) if prefix_builder else f"Task: {prompt}\nResult:"
        prefix_ids = tokenizer.encode(prefix, add_bos=True, add_eos=False)
        result_ids = tokenizer.encode(result, add_bos=False, add_eos=True)

        # Never silently truncate a structured CAD target. Losing the closing
        # JSON tokens teaches the model incomplete plans that cannot compile.
        if len(result_ids) > context - 1:
            raise ValueError(
                f"Target for prompt {prompt!r} exceeds the model context "
                f"({len(result_ids)} target tokens; limit {context - 1})."
            )

        # Keep the complete target and, when necessary, retain the beginning
        # token plus the most recent prompt tokens. The target always survives.
        available_prefix = context + 1 - len(result_ids)
        if available_prefix < 1:
            raise ValueError("No context capacity remains for the prompt.")
        if len(prefix_ids) > available_prefix:
            if available_prefix == 1:
                prefix_ids = prefix_ids[:1]
            else:
                prefix_ids = [prefix_ids[0], *prefix_ids[-(available_prefix - 1):]]
        ids = prefix_ids + result_ids
        if len(ids) < 3:
            raise ValueError(f"Training sequence for {prompt!r} is too short.")

        x = ids[:-1]
        y = ids[1:]
        result_start = len(prefix_ids)
        for index in range(len(y)):
            if index + 1 < result_start:
                y[index] = pad

        x += [pad] * (context - len(x))
        y += [pad] * (context - len(y))
        xs.append(x[:context])
        ys.append(y[:context])

    if not xs:
        raise ValueError("Worker dataset produced no usable sequences.")
    return np.asarray(xs, dtype=np.int32), np.asarray(ys, dtype=np.int32)


CAD_WORKER_CONTEXT_LENGTH = 512


def expand_worker_context(
    base_model: OriLanguageModel,
    base_config: OriLMConfig,
    *,
    worker_id: str,
) -> tuple[OriLanguageModel, OriLMConfig]:
    """Create a longer-context specialist while preserving every base weight.

    Ori Small's learned position table is 256 rows. A 3D CAD response can be
    longer than that, so the specialist gets a 512-token table. The original
    token, transformer, normalization, and first 256 position weights are
    copied byte-for-byte; only the additional position rows are initialized
    from the last learned row and then trained on the specialist data.
    """
    target_context = (
        max(base_config.context_length, CAD_WORKER_CONTEXT_LENGTH)
        if worker_id == "ori-3d"
        else base_config.context_length
    )
    if target_context == base_config.context_length:
        return base_model, base_config

    worker_config = replace(base_config, context_length=target_context)
    expanded = OriLanguageModel(
        worker_config, name=f"{worker_id}_language_model"
    )
    expanded(tf.zeros((1, min(2, target_context)), dtype=tf.int32))

    source_weights = base_model.get_weights()
    expanded_weights = expanded.get_weights()
    if len(source_weights) != len(expanded_weights):
        raise RuntimeError("Context expansion changed the model weight count.")

    base_position_shape = tuple(base_model.positions.embeddings.shape)
    expanded_position_shape = tuple(expanded.positions.embeddings.shape)
    mismatch_indices = [
        index
        for index, (source, target) in enumerate(
            zip(source_weights, expanded_weights)
        )
        if source.shape != target.shape
    ]
    source_position_index = next(
        index for index, variable in enumerate(base_model.weights)
        if "position_embedding/embeddings" in (getattr(variable, "path", None) or getattr(variable, "name", ""))
    )
    expanded_position_index = next(
        index for index, variable in enumerate(expanded.weights)
        if "position_embedding/embeddings" in (getattr(variable, "path", None) or getattr(variable, "name", ""))
    )
    if (
        base_position_shape[0] >= expanded_position_shape[0]
        or base_position_shape[1:] != expanded_position_shape[1:]
        or mismatch_indices != [source_position_index]
        or source_position_index != expanded_position_index
    ):
        raise RuntimeError(
            "Unexpected model-weight shape change while extending the 3D context: "
            f"mismatches={mismatch_indices}, position={base_position_shape}"
            f"->{expanded_position_shape}."
        )

    for index, (source, target) in enumerate(
        zip(source_weights, expanded_weights)
    ):
        if index != source_position_index:
            expanded_weights[index] = source.copy()
            continue

        # Do not interpolate or rescale the original rows: their learned
        # meaning must remain identical to the pretrained Ori Small model.
        grown_positions = target.copy()
        grown_positions[: source.shape[0]] = source
        grown_positions[source.shape[0] :] = source[-1]
        expanded_weights[index] = grown_positions

    expanded.set_weights(expanded_weights)
    return expanded, worker_config


def train_worker(
    worker_id: str,
    pairs: list[tuple[str, str]],
    output: Path,
    base_model_dir: Path,
    *,
    epochs: int,
    learning_rate: float = 1e-5,
    eval_pairs: list[tuple[str, str]] | None = None,
) -> None:
    """Fine-tune an isolated worker from the already-trained Ori Small checkpoint.

    A specialist is never initialized from random weights: it inherits the
    base model's tokenizer, architecture, and learned language weights before
    task-specific training begins.
    """
    config_path = base_model_dir / "config.json"
    tokenizer_path = base_model_dir / "ori_tokenizer.model"
    weights_path = base_model_dir / "model.weights.h5"
    missing = [
        str(path)
        for path in (config_path, tokenizer_path, weights_path)
        if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "A complete pretrained Ori Small checkpoint is required for "
            "specialist fine-tuning: " + ", ".join(missing)
        )

    config = OriLMConfig(**json.loads(config_path.read_text(encoding="utf-8")))
    tokenizer = OriTokenizer.load(tokenizer_path)
    if config.vocab_size != tokenizer.vocab_size:
        raise ValueError("Ori Small config and tokenizer vocabulary sizes do not match.")

    output.mkdir(parents=True, exist_ok=True)

    # Coder continuation starts from the cached specialist checkpoint when its
    # config and tokenizer still match. Otherwise it safely falls back to Ori
    # Small. This makes repeated Coder passes incremental instead of restarting
    # from the base model every time.
    initialization_source = "ori-small-base"
    previous_config_path = output / "config.json"
    previous_tokenizer_path = output / "ori_tokenizer.model"
    previous_weights_path = output / "model.weights.h5"
    use_cached_coder = False
    if worker_id == "ori-coder" and all(
        item.is_file()
        for item in (
            previous_config_path,
            previous_tokenizer_path,
            previous_weights_path,
        )
    ):
        try:
            previous_config = OriLMConfig(
                **json.loads(previous_config_path.read_text(encoding="utf-8"))
            )
            same_config = asdict(previous_config) == asdict(config)
            same_tokenizer = (
                hashlib.sha256(previous_tokenizer_path.read_bytes()).digest()
                == hashlib.sha256(tokenizer_path.read_bytes()).digest()
            )
            use_cached_coder = same_config and same_tokenizer
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            use_cached_coder = False

    # Load base weights first; then replace them with a compatible cached Coder
    # checkpoint when one exists. The 3D worker still expands context from base.
    base_model = OriLanguageModel(config, name=f"{worker_id}_base_language_model")
    base_model(tf.zeros((1, min(2, config.context_length)), dtype=tf.int32))
    base_model.load_weights(weights_path)
    base_weights = (
        [weight.copy() for weight in base_model.get_weights()]
        if worker_id == "ori-coder" else None
    )
    if use_cached_coder:
        try:
            base_model.load_weights(previous_weights_path)
            initialization_source = "cached-ori-coder"
            print("Continuing Ori Coder from its cached specialist checkpoint.", flush=True)
        except Exception as exc:
            # A stale/corrupt cache must never take down the live model build.
            base_model.set_weights(base_weights)
            use_cached_coder = False
            print(
                "Cached Ori Coder checkpoint could not be loaded; safely "
                f"falling back to Ori Small ({type(exc).__name__}).",
                flush=True,
            )
    if worker_id == "ori-coder" and not use_cached_coder:
        print("No compatible cached Ori Coder checkpoint; initializing from Ori Small.", flush=True)

    shutil.copy2(tokenizer_path, output / "ori_tokenizer.model")
    model, config = expand_worker_context(
        base_model, config, worker_id=worker_id
    )
    (output / "config.json").write_text(
        json.dumps(asdict(config), indent=2),
        encoding="utf-8",
    )

    if worker_id == "ori-coder" and eval_pairs:
        overlaps = example_overlaps(pairs, eval_pairs)
        if overlaps["prompts"] or overlaps["targets"]:
            raise RuntimeError(
                "Ori Coder evaluation data overlaps training data: "
                f"{len(overlaps['prompts'])} prompts, {len(overlaps['targets'])} targets."
            )
        print(
            f"Ori Coder data audit passed: {len(pairs)} train examples, "
            f"{len(eval_pairs)} held-out prompts, no exact prompt/target overlap.",
            flush=True,
        )

    prefix_builder = cad_task_prefix if worker_id == "ori-3d" else None
    x, y = make_arrays(pairs, tokenizer, config.context_length, prefix_builder)
    validation_data = None
    validation_group_count = 0
    target_groups: dict[str, list[int]] = {}
    for index, (_, target) in enumerate(pairs):
        normalized_target = " ".join(target.split())
        target_groups.setdefault(normalized_target, []).append(index)

    # Keep paraphrases of the same exact target together. A row-wise random
    # split can leak identical geometry into train and validation and produce
    # falsely reassuring validation loss.
    if len(x) >= 10 and len(target_groups) >= 2:
        rng = np.random.default_rng(43)
        group_keys = list(target_groups)
        rng.shuffle(group_keys)
        validation_group_count = max(
            1,
            min(len(group_keys) - 1, int(round(len(group_keys) * 0.15))),
        )
        validation_targets = set(group_keys[:validation_group_count])
        validation_indices = np.asarray([
            index
            for target_key in validation_targets
            for index in target_groups[target_key]
        ], dtype=np.int32)
        training_indices = np.asarray([
            index
            for target_key, indices in target_groups.items()
            if target_key not in validation_targets
            for index in indices
        ], dtype=np.int32)
        validation_data = (x[validation_indices], y[validation_indices])
        x, y = x[training_indices], y[training_indices]

    eval_x = eval_y = None
    baseline_evaluation = None
    initial_weights = (
        [weight.copy() for weight in model.get_weights()]
        if worker_id == "ori-coder" else None
    )
    if eval_pairs:
        eval_x, eval_y = make_arrays(
            eval_pairs, tokenizer, config.context_length, prefix_builder
        )

    model.compile(
        optimizer=tf.keras.optimizers.AdamW(
            learning_rate=learning_rate,
            weight_decay=1e-5,
            clipnorm=0.5,
        ),
        loss=MaskedCausalLoss(config.pad_id),
    )
    if worker_id == "ori-coder":
        if eval_x is None or eval_y is None:
            raise RuntimeError("Ori Coder continuation requires held-out coding prompts.")
        baseline_evaluation = float(model.evaluate(eval_x, eval_y, verbose=0))
        print(
            "Ori Coder baseline held-out evaluation: "
            f"loss={baseline_evaluation:.6f} source={initialization_source}",
            flush=True,
        )
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=2, restore_best_weights=True
        )
    ]
    training_batch_size = 4 if worker_id == "ori-3d" else 8
    history = model.fit(
        x,
        y,
        batch_size=training_batch_size,
        epochs=epochs,
        shuffle=True,
        verbose=1,
        validation_data=validation_data,
        callbacks=callbacks,
    )
    candidate_evaluation = None
    evaluation = None
    if eval_x is not None and eval_y is not None:
        candidate_evaluation = float(model.evaluate(eval_x, eval_y, verbose=0))
        evaluation = candidate_evaluation

    candidate_promoted = True
    if worker_id == "ori-coder":
        candidate_promoted = candidate_improves_eval_loss(
            candidate_evaluation, baseline_evaluation
        )
        if not candidate_promoted:
            # Restore the exact pre-training Coder checkpoint. The Render build
            # can complete without replacing a specialist with a regression.
            model.set_weights(initial_weights)
            evaluation = float(model.evaluate(eval_x, eval_y, verbose=0))
            print(
                "Ori Coder candidate rejected; retaining the previous checkpoint. "
                f"baseline_loss={baseline_evaluation:.6f} "
                f"candidate_loss={candidate_evaluation:.6f}",
                flush=True,
            )
        else:
            print(
                "Ori Coder candidate accepted: "
                f"baseline_loss={baseline_evaluation:.6f} "
                f"candidate_loss={candidate_evaluation:.6f}",
                flush=True,
            )

    cad_quality = None
    if worker_id == "ori-3d":
        if not eval_pairs:
            raise RuntimeError("Ori 3D bootstrap requires held-out geometry prompts.")
        cad_quality = evaluate_cad_generation(model, tokenizer, eval_pairs)
        print(
            "Ori 3D reference-matching solid generation: "
            f"{cad_quality['valid_plans']}/{cad_quality['examples']} "
            f"({cad_quality['pass_rate']:.1%})",
            flush=True,
        )
        report_path = output / "cad_quality_report.json"
        report_path.write_text(
            json.dumps(cad_quality, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print("Ori 3D held-out diagnostics:", flush=True)
        for item in cad_quality["details"]:
            print(json.dumps({
                "prompt": item["prompt"],
                "valid": item["valid"],
                "compiled": item["compiled"],
                "closed_nonzero_volume_solid": item["closed_nonzero_volume_solid"],
                "matches_reference_geometry": item["matches_reference_geometry"],
                "error": item["error"],
                "generated_preview": item["generated_preview"],
            }, ensure_ascii=False), flush=True)
        if cad_quality["pass_rate"] < 0.70:
            raise RuntimeError(
                "Ori 3D quality gate failed: fewer than 70% of held-out prompts "
                "produced exact, compiler-valid, closed, non-zero-volume reference geometry. "
                "No worker weights were promoted."
            )

    summary = {
        "worker": worker_id,
        "initialized_from_pretrained_ori_small": True,
        "context_length": config.context_length,
        "context_expanded_for_long_cad_targets": (
            worker_id == "ori-3d" and config.context_length > 256
        ),
        "training_batch_size": training_batch_size,
        "base_model_dir": str(base_model_dir),
        "initialization_source": initialization_source,
        "baseline_held_out_eval_loss": finite_metric_or_none(baseline_evaluation),
        "candidate_held_out_eval_loss": finite_metric_or_none(candidate_evaluation),
        "candidate_promoted": candidate_promoted,
        "promotion_gate": "held_out_loss_must_strictly_improve" if worker_id == "ori-coder" else ("exact_reference_geometry_at_least_70_percent" if worker_id == "ori-3d" else "none"),
        "training_examples": len(pairs),
        "epochs_requested": epochs,
        "epochs_completed": len(history.history["loss"]),
        "final_training_loss": finite_metric_or_none(history.history["loss"][-1]),
        "validation_split_strategy": "grouped_by_exact_target",
        "unique_target_groups": len(target_groups),
        "validation_target_groups": validation_group_count,
        "complete_targets_required": True,
        "final_validation_loss": (
            finite_metric_or_none(history.history["val_loss"][-1])
            if "val_loss" in history.history else None
        ),
        "held_out_eval_examples": len(eval_pairs or []),
        "held_out_eval_loss": finite_metric_or_none(evaluation),
        "evaluation_is_diagnostic_not_a_promotion_gate": worker_id not in {"ori-3d", "ori-coder"},
    }
    if cad_quality is not None:
        summary["compiler_valid_generation"] = cad_quality
        summary["quality_gate_passed"] = True

    (output / "training_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    model.save_weights(output / "model.weights.h5")
    print(f"{worker_id} saved: {len(pairs)} examples -> {output}", flush=True)
    if eval_pairs:
        print(
            f"{worker_id} held-out evaluation: examples={len(eval_pairs)} loss={evaluation:.6f}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model-dir", default="artifacts/ori-small")
    parser.add_argument("--output-root", default="artifacts")
    parser.add_argument("--code-epochs", type=int, default=10)
    parser.add_argument("--cad-epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--worker", choices=("coder", "3d", "all"), default="coder")
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(args.seed)
    base_model_dir = Path(args.base_model_dir)

    if args.worker in ("coder", "all"):
        train_worker(
            "ori-coder",
            coding_examples(),
            Path(args.output_root) / "ori-coder",
            base_model_dir,
            epochs=args.code_epochs,
            learning_rate=1e-5,
            eval_pairs=coding_eval_examples(),
        )
    if args.worker in ("3d", "all"):
        train_worker(
            "ori-3d",
            cad_examples(),
            Path(args.output_root) / "ori-3d",
            base_model_dir,
            epochs=args.cad_epochs,
            learning_rate=2e-5,
            eval_pairs=cad_eval_examples(),
        )


if __name__ == "__main__":
    main()
