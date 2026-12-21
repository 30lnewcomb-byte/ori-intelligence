"""Train Ori's specialized TensorFlow workers.

The workers share Ori's English tokenizer but have separate weights and smaller
task-focused Transformer configurations.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import tensorflow as tf

try:
    # Direct script execution from the tensorflow_core directory.
    from ori_model import OriLMConfig, OriLanguageModel, OriTokenizer
    from cad_compiler import compile_cad_plan
    from chat_protocol import extract_json_object
except ModuleNotFoundError:
    # Package import from the repository root (used by the regression tests).
    from tensorflow_core.ori_model import OriLMConfig, OriLanguageModel, OriTokenizer
    from tensorflow_core.cad_compiler import compile_cad_plan
    from tensorflow_core.chat_protocol import extract_json_object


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
        ("Write a SQL query to count orders per customer, including only customers with orders.", 'SELECT customer_id, COUNT(*) AS order_count\nFROM orders\nGROUP BY customer_id\nORDER BY order_count DESC;'),
        ("Write a JavaScript function that safely reads a nested property with a fallback.", 'function getCity(user) {\n  return user?.address?.city ?? "Unknown";\n}'),
        ("Write a Python function that streams a large text file line by line.", 'def nonempty_lines(path):\n    with open(path, "r", encoding="utf-8") as file:\n        for line in file:\n            if line.strip():\n                yield line.rstrip("\\n")'),
        ("Write a TypeScript generic type for a paginated list.", 'type Page<T> = { items: T[]; total: number; nextCursor?: string };'),
        ("Write JavaScript that runs two promises concurrently and returns both results.", 'async function loadBoth(first, second) {\n  return Promise.all([first(), second()]);\n}'),
        ("Write SQL that returns customers even when they have no orders.", 'SELECT customers.id, orders.id AS order_id\nFROM customers\nLEFT JOIN orders ON orders.customer_id = customers.id;'),
        ("Write CSS that adds a visible focus style for keyboard users.", ':focus-visible { outline: 2px solid currentColor; outline-offset: 2px; }'),
        ("Write a Python function that checks a value is a non-empty list.", 'def is_nonempty_list(value):\n    return isinstance(value, list) and len(value) > 0'),
        ("Write a JavaScript function that safely parses an integer with a fallback.", 'function parseInteger(value, fallback = 0) {\n  const result = Number.parseInt(value, 10);\n  return Number.isNaN(result) ? fallback : result;\n}'),
        ("Write a TypeScript discriminated union for loading, success, and error states.", 'type State<T> =\n  | { status: "loading" }\n  | { status: "success"; data: T }\n  | { status: "error"; message: string };'),
        ("Write a Python context manager that opens a UTF-8 text file.", 'from contextlib import contextmanager\n\n@contextmanager\ndef open_text(path):\n    file = open(path, "r", encoding="utf-8")\n    try:\n        yield file\n    finally:\n        file.close()'),

    ]

def _cad_plan(operations: list[dict]) -> str:
    return json.dumps({"operations": operations}, separators=(",", ":"))


def cad_examples() -> list[tuple[str, str]]:
    """Generate varied, compiler-valid parametric CAD training examples."""
    pairs: list[tuple[str, str]] = []

    def add(prompts: list[str], operations: list[dict]) -> None:
        result = _cad_plan(operations)
        pairs.extend((prompt, result) for prompt in prompts)

    # Dimensional solids: vary all axes rather than teaching one repeated cube.
    for x, y, z in [
        (18, 12, 4), (24, 16, 6), (32, 20, 8), (40, 25, 5),
        (45, 30, 10), (52, 24, 7), (60, 35, 12), (28, 28, 14),
        (72, 42, 9), (36, 18, 3),
    ]:
        shape = [{"kind": "cube", "size": [x, y, z], "center": True}]
        add([
            f"Create a rectangular solid measuring {x} by {y} by {z} millimeters.",
            f"Make a centered box with dimensions {x} x {y} x {z} mm.",
            f"Generate a {x}mm wide, {y}mm deep, {z}mm tall block.",
        ], shape)

    for radius, height in [
        (4, 12), (6, 18), (9, 22), (11, 28), (14, 32),
        (16, 40), (7, 26), (12, 16),
    ]:
        shape = [{"kind": "cylinder", "radius": radius, "height": height, "center": True}]
        add([
            f"Create a cylinder with radius {radius} mm and height {height} mm.",
            f"Make a round post {height} mm tall with a {radius} mm radius.",
        ], shape)

    for size in (8, 14, 22, 30, 38, 46):
        add([
            f"Create a centered cube with {size} mm sides.",
            f"Make a {size} millimeter cube for a 3D print.",
        ], [{"kind": "cube", "size": [size, size, size], "center": True}])

    # Mounting plates with four real through-holes.
    for width, depth, thickness, radius in [
        (48, 32, 5, 2), (60, 40, 6, 3), (72, 48, 8, 3),
        (80, 50, 6, 4), (90, 60, 10, 4), (54, 42, 4, 2.5),
    ]:
        holes = [
            {
                "kind": "translate",
                "value": [x, y, 0],
                "shape": {"kind": "cylinder", "radius": radius, "height": thickness + 2, "center": True},
            }
            for x in (-width / 3, width / 3)
            for y in (-depth / 3, depth / 3)
        ]
        operations = [{
            "kind": "difference",
            "shapes": [
                {"kind": "cube", "size": [width, depth, thickness], "center": True},
                *holes,
            ],
        }]
        add([
            f"Create a {width} by {depth} mm mounting plate, {thickness} mm thick, with four {radius} mm radius through-holes.",
            f"Model a rectangular mounting plate {width}x{depth}x{thickness} mm with four corner holes of radius {radius} mm.",
        ], operations)

    # Washers and hollow tubes use a subtractive inner cylinder.
    for outer, inner, height in [
        (12, 5, 4), (16, 6, 5), (20, 8, 6), (24, 10, 8),
        (10, 4, 3), (18, 7, 10),
    ]:
        add([
            f"Create a washer with outer radius {outer} mm, inner radius {inner} mm, and thickness {height} mm.",
            f"Make a flat ring, {outer} mm outside radius and {inner} mm hole radius, {height} mm tall.",
        ], [{
            "kind": "difference",
            "shapes": [
                {"kind": "cylinder", "radius": outer, "height": height, "center": True},
                {"kind": "cylinder", "radius": inner, "height": height + 2, "center": True},
            ],
        }])

    for outer, inner, height in [
        (10, 7, 30), (14, 10, 45), (18, 13, 55), (8, 5, 24),
    ]:
        add([
            f"Create a hollow tube with outer radius {outer} mm, inner radius {inner} mm, and length {height} mm.",
            f"Model a pipe {height} mm long with a {outer} mm outside radius and {inner} mm inside radius.",
        ], [{
            "kind": "difference",
            "shapes": [
                {"kind": "cylinder", "radius": outer, "height": height, "center": True},
                {"kind": "cylinder", "radius": inner, "height": height + 2, "center": True},
            ],
        }])

    # Right-angle brackets: two intersecting solids in a single union.
    for width, depth, thickness, height in [
        (36, 24, 5, 30), (44, 28, 6, 38), (52, 32, 6, 42),
        (60, 36, 8, 48), (32, 20, 4, 26),
    ]:
        operations = [{
            "kind": "union",
            "shapes": [
                {"kind": "cube", "size": [width, depth, thickness], "center": True},
                {
                    "kind": "translate",
                    "value": [0, (depth - thickness) / 2, height / 2],
                    "shape": {"kind": "cube", "size": [width, thickness, height], "center": True},
                },
            ],
        }]
        add([
            f"Create an L-shaped mounting bracket with a {width} mm wide base, {depth} mm depth, {height} mm upright, and {thickness} mm material.",
            f"Model a right-angle bracket, {width} mm wide and {height} mm high, using {thickness} mm thick walls.",
        ], operations)

    # Open trays and shallow enclosures.
    for width, depth, height, wall in [
        (50, 40, 18, 3), (64, 48, 22, 3), (80, 60, 25, 4), (42, 32, 14, 2),
    ]:
        add([
            f"Create an open-top tray {width} by {depth} by {height} mm with {wall} mm walls.",
            f"Make a rectangular tray with outside dimensions {width}x{depth}x{height} mm and {wall} mm wall thickness.",
        ], [{
            "kind": "difference",
            "shapes": [
                {"kind": "cube", "size": [width, depth, height], "center": True},
                {
                    "kind": "translate",
                    "value": [0, 0, wall],
                    "shape": {"kind": "cube", "size": [width - 2 * wall, depth - 2 * wall, height], "center": True},
                },
            ],
        }])

    # Translation and rotation teach the model to compose transformations.
    for angle, x, y, z, size in [
        (15, 4, 0, 0, 18), (30, 0, 6, 0, 22),
        (45, 0, 0, 8, 26), (90, 5, 5, 0, 14),
    ]:
        add([
            f"Create a {size} mm cube rotated {angle} degrees around the Z axis and translated to {x}, {y}, {z}.",
            f"Place a {size} mm cube at ({x}, {y}, {z}) and rotate it {angle} degrees about Z.",
        ], [{
            "kind": "translate",
            "value": [x, y, z],
            "shape": {
                "kind": "rotate",
                "value": [0, 0, angle],
                "shape": {"kind": "cube", "size": [size, size, size], "center": True},
            },
        }])

    mesh_examples = [
        ("a square pyramid", {
            "operations": [{"kind": "mesh", "vertices": [
                [-10, -10, 0], [10, -10, 0], [10, 10, 0], [-10, 10, 0], [0, 0, 18],
            ], "triangles": [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]]}],
        }),
        ("a tetrahedron", {
            "operations": [{"kind": "mesh", "vertices": [
                [0, 0, 14], [-10, -8, 0], [10, -8, 0], [0, 12, 0],
            ], "triangles": [[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]]}],
        }),
        ("a triangular prism", {
            "operations": [{"kind": "mesh", "vertices": [
                [0, 0, 0], [24, 0, 0], [0, 18, 0],
                [0, 0, 12], [24, 0, 12], [0, 18, 12],
            ], "triangles": [
                [0, 1, 2], [3, 5, 4], [0, 3, 4], [0, 4, 1],
                [1, 4, 5], [1, 5, 2], [2, 5, 3], [2, 3, 0],
            ]}],
        }),
    ]
    for description, plan in mesh_examples:
        serialized = json.dumps(plan, separators=(",", ":"))
        pairs.extend([
            (f"Create {description} as a triangular mesh.", serialized),
            (f"Build {description} from vertices and triangular faces.", serialized),
            (f"Generate a mesh for {description}.", serialized),
        ])

    # Explicit operation vocabulary helps the model learn valid composition.
    vocabulary_plan = _cad_plan([{
        "kind": "difference",
        "shapes": [
            {"kind": "cube", "size": [30, 20, 5], "center": True},
            {"kind": "translate", "value": [0, 0, 0],
             "shape": {"kind": "cylinder", "radius": 3, "height": 7, "center": True}},
        ],
    }])
    pairs.extend([
        ("A CAD difference subtracts later shapes from the first shape.", vocabulary_plan),
        ("Use a union to combine two solids into one part.", _cad_plan([{
            "kind": "union",
            "shapes": [
                {"kind": "cube", "size": [20, 10, 4], "center": True},
                {"kind": "translate", "value": [0, 8, 5],
                 "shape": {"kind": "cube", "size": [20, 4, 10], "center": True}},
            ],
        }])),
    ])
    return pairs


def cad_eval_examples() -> list[tuple[str, str]]:
    """Independent geometry prompts used only for held-out CAD validation."""
    specs = [
        ("Create a 34 by 22 by 6 mm centered rectangular block.",
         [{"kind": "cube", "size": [34, 22, 6], "center": True}]),
        ("Make a cylinder with radius 13 mm and height 36 mm.",
         [{"kind": "cylinder", "radius": 13, "height": 36, "center": True}]),
        ("Create a 66 by 44 mm plate, 7 mm thick, with four 3 mm radius holes.",
         [{"kind": "difference", "shapes": [
             {"kind": "cube", "size": [66, 44, 7], "center": True},
             *[
                 {"kind": "translate", "value": [x, y, 0],
                  "shape": {"kind": "cylinder", "radius": 3, "height": 9, "center": True}}
                 for x in (-22, 22) for y in (-14, 14)
             ],
         ]}]),
        ("Model a washer with 22 mm outer radius, 9 mm inner radius, and 7 mm thickness.",
         [{"kind": "difference", "shapes": [
             {"kind": "cylinder", "radius": 22, "height": 7, "center": True},
             {"kind": "cylinder", "radius": 9, "height": 9, "center": True},
         ]}]),
        ("Create a hollow pipe with 12 mm outer radius, 8 mm inner radius, and 42 mm length.",
         [{"kind": "difference", "shapes": [
             {"kind": "cylinder", "radius": 12, "height": 42, "center": True},
             {"kind": "cylinder", "radius": 8, "height": 44, "center": True},
         ]}]),
        ("Create an open-top 58 by 46 by 20 mm tray with 3 mm walls.",
         [{"kind": "difference", "shapes": [
             {"kind": "cube", "size": [58, 46, 20], "center": True},
             {"kind": "translate", "value": [0, 0, 3],
              "shape": {"kind": "cube", "size": [52, 40, 20], "center": True}},
         ]}]),
        ("Make an L bracket 40 mm wide, 26 mm deep, 34 mm high, with 5 mm material.",
         [{"kind": "union", "shapes": [
             {"kind": "cube", "size": [40, 26, 5], "center": True},
             {"kind": "translate", "value": [0, 10.5, 17],
              "shape": {"kind": "cube", "size": [40, 5, 34], "center": True}},
         ]}]),
        ("Rotate a 16 mm cube 60 degrees around the Z axis.",
         [{"kind": "rotate", "value": [0, 0, 60],
           "shape": {"kind": "cube", "size": [16, 16, 16], "center": True}}]),
        ("Create a pyramid using five vertices and four triangular side faces.",
         [{"kind": "mesh", "vertices": [
             [-12, -12, 0], [12, -12, 0], [12, 12, 0], [-12, 12, 0], [0, 0, 20],
         ], "triangles": [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]]}]),
        ("Build a union of a 24 mm cube and a translated 10 mm cube.",
         [{"kind": "union", "shapes": [
             {"kind": "cube", "size": [24, 24, 24], "center": True},
             {"kind": "translate", "value": [0, 0, 15],
              "shape": {"kind": "cube", "size": [10, 10, 10], "center": True}},
         ]}]),
    ]
    return [(prompt, _cad_plan(operations)) for prompt, operations in specs]


def evaluate_cad_generation(
    model: OriLanguageModel,
    tokenizer: OriTokenizer,
    eval_pairs: list[tuple[str, str]],
) -> dict:
    """Measure whether held-out prompts produce JSON plans the CAD compiler accepts."""
    details = []
    for prompt, _ in eval_pairs:
        generated, _ = model.generate(
            tokenizer,
            f"Task: {prompt}\nResult:",
            max_new_tokens=180,
            temperature=0.1,
            top_k=1,
        )
        plan = extract_json_object(generated)
        error = None
        try:
            if plan is None:
                raise ValueError("No JSON CAD plan was generated.")
            compile_cad_plan(plan)
            valid = True
        except (TypeError, ValueError) as exc:
            valid = False
            error = str(exc)
        details.append({"prompt": prompt, "valid": valid, "error": error})
    passed = sum(1 for item in details if item["valid"])
    return {
        "examples": len(details),
        "valid_plans": passed,
        "pass_rate": passed / len(details) if details else 0.0,
        "details": details,
    }


def make_arrays(
    pairs: list[tuple[str, str]],
    tokenizer: OriTokenizer,
    context: int,
) -> tuple[np.ndarray, np.ndarray]:
    xs: list[list[int]] = []
    ys: list[list[int]] = []
    pad = tokenizer.vocab["<pad>"]

    for prompt, result in pairs:
        prefix = f"Task: {prompt}\nResult:"
        prefix_ids = tokenizer.encode(prefix, add_bos=True, add_eos=False)
        result_ids = tokenizer.encode(result, add_bos=False, add_eos=True)
        ids = (prefix_ids + result_ids)[: context + 1]
        if len(ids) < 3:
            continue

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


def train_worker(
    worker_id: str,
    pairs: list[tuple[str, str]],
    tokenizer: OriTokenizer,
    output: Path,
    tokenizer_file: Path,
    *,
    epochs: int,
    d_model: int,
    num_layers: int,
    d_ff: int,
    learning_rate: float,
    eval_pairs: list[tuple[str, str]] | None = None,
) -> None:
    if not tokenizer_file.is_file():
        raise FileNotFoundError(f"Tokenizer artifact not found: {tokenizer_file}")

    output.mkdir(parents=True, exist_ok=True)
    shutil.copy2(tokenizer_file, output / "ori_tokenizer.model")
    config = OriLMConfig(
        vocab_size=tokenizer.vocab_size,
        context_length=256,
        d_model=d_model,
        num_heads=4,
        num_layers=num_layers,
        d_ff=d_ff,
        dropout=0.1,
    )
    model = OriLanguageModel(config, name=f"{worker_id}_language_model")
    model(tf.zeros((1, config.context_length), dtype=tf.int32))
    model.compile(
        optimizer=tf.keras.optimizers.AdamW(
            learning_rate=learning_rate,
            weight_decay=1e-4,
            clipnorm=1.0,
        ),
        loss=MaskedCausalLoss(config.pad_id),
    )
    x, y = make_arrays(pairs, tokenizer, config.context_length)
    validation_data = None
    if len(x) >= 10:
        rng = np.random.default_rng(43)
        order = rng.permutation(len(x))
        validation_count = max(1, int(len(order) * 0.15))
        validation_indices = order[:validation_count]
        training_indices = order[validation_count:]
        validation_data = (x[validation_indices], y[validation_indices])
        x, y = x[training_indices], y[training_indices]

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=2, restore_best_weights=True
        )
    ]
    history = model.fit(
        x,
        y,
        batch_size=8,
        epochs=epochs,
        shuffle=True,
        verbose=1,
        validation_data=validation_data,
        callbacks=callbacks,
    )
    evaluation = None
    if eval_pairs:
        eval_x, eval_y = make_arrays(eval_pairs, tokenizer, config.context_length)
        evaluation = float(model.evaluate(eval_x, eval_y, verbose=0))
    if worker_id == "ori-coder" and (evaluation is None or not np.isfinite(evaluation)):
        raise RuntimeError("Ori Coder bootstrap requires a finite held-out evaluation loss.")

    cad_quality = None
    if worker_id == "ori-3d":
        if not eval_pairs:
            raise RuntimeError("Ori 3D bootstrap requires held-out geometry prompts.")
        cad_quality = evaluate_cad_generation(model, tokenizer, eval_pairs)
        print(
            "Ori 3D compiler-valid generation: "
            f"{cad_quality['valid_plans']}/{cad_quality['examples']} "
            f"({cad_quality['pass_rate']:.1%})"
        )
        if cad_quality["pass_rate"] < 0.40:
            raise RuntimeError(
                "Ori 3D quality gate failed: fewer than 40% of held-out prompts "
                "produced compiler-valid CAD plans. No worker weights were promoted."
            )

    summary = {
        "worker": worker_id,
        "training_examples": len(pairs),
        "epochs_requested": epochs,
        "epochs_completed": len(history.history["loss"]),
        "final_training_loss": float(history.history["loss"][-1]),
        "final_validation_loss": (
            float(history.history["val_loss"][-1])
            if "val_loss" in history.history else None
        ),
        "held_out_eval_examples": len(eval_pairs or []),
        "held_out_eval_loss": evaluation,
        "evaluation_is_diagnostic_not_a_promotion_gate": worker_id != "ori-3d",
    }
    if cad_quality is not None:
        summary["compiler_valid_generation"] = cad_quality
        summary["quality_gate_passed"] = True
    (output / "training_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    (output / "config.json").write_text(
        json.dumps(config.__dict__, indent=2),
        encoding="utf-8",
    )
    model.save_weights(output / "model.weights.h5")
    print(f"{worker_id} saved: {len(pairs)} examples -> {output}")
    if eval_pairs:
        print(f"{worker_id} held-out evaluation: examples={len(eval_pairs)} loss={evaluation:.6f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", default="artifacts/ori-small/ori_tokenizer.model")
    parser.add_argument("--output-root", default="artifacts")
    parser.add_argument("--code-epochs", type=int, default=10)
    parser.add_argument("--cad-epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--worker", choices=("coder", "3d", "all"), default="coder")
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(args.seed)
    tokenizer = OriTokenizer.load(args.tokenizer)

    if args.worker in ("coder", "all"):
        train_worker(
            "ori-coder",
            coding_examples(),
            tokenizer,
            Path(args.output_root) / "ori-coder",
            Path(args.tokenizer),
            epochs=args.code_epochs,
            d_model=128,
            num_layers=3,
            d_ff=512,
            learning_rate=8e-5,
            eval_pairs=coding_eval_examples(),
        )
    if args.worker in ("3d", "all"):
        train_worker(
            "ori-3d",
            cad_examples(),
            tokenizer,
            Path(args.output_root) / "ori-3d",
            Path(args.tokenizer),
            epochs=args.cad_epochs,
            d_model=128,
            num_layers=3,
            d_ff=512,
            learning_rate=8e-5,
            eval_pairs=cad_eval_examples(),
        )


if __name__ == "__main__":
    main()
