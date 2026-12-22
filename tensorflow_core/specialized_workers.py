"""Specialized native TensorFlow workers for Ori.

Ori routes tasks internally. Workers only transform an assigned task into a
learned result; platform permissions and tool execution remain server-side.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import tensorflow as tf

from tensorflow_core.ori_model import OriLMConfig, OriLanguageModel, OriTokenizer
from tensorflow_core.cad_training_data import cad_task_prefix
from tensorflow_core.cad_decoding import generate_cad_candidates


@dataclass(frozen=True)
class WorkerSpec:
    worker_id: str
    task: str
    model_dir: str


WORKERS = {
    "coding": WorkerSpec("ori-coder", "code-generation", "artifacts/ori-coder"),
    "3d": WorkerSpec("ori-3d", "parametric-cad-and-mesh-generation", "artifacts/ori-3d"),
}


@dataclass
class LoadedWorker:
    spec: WorkerSpec
    model: OriLanguageModel
    tokenizer: OriTokenizer


def load_worker(spec: WorkerSpec) -> LoadedWorker | None:
    root = Path(spec.model_dir)
    config_path = root / "config.json"
    tokenizer_path = root / "ori_tokenizer.model"
    weights_path = root / "model.weights.h5"

    if not (config_path.exists() and tokenizer_path.exists() and weights_path.exists()):
        return None

    try:
        config = OriLMConfig(**json.loads(config_path.read_text(encoding="utf-8")))
        tokenizer = OriTokenizer.load(tokenizer_path)
        model = OriLanguageModel(config, name=f"{spec.worker_id}_language_model")
        model(tf.zeros((1, min(2, config.context_length)), dtype=tf.int32))
        model.load_weights(weights_path)
        return LoadedWorker(spec=spec, model=model, tokenizer=tokenizer)
    except Exception:
        return None


def generate_worker(
    worker: LoadedWorker,
    prompt: str,
    *,
    max_tokens: int | None = None,
    temperature: float = 0.15,
    top_k: int = 8,
) -> str:
    token_budget = max_tokens if max_tokens is not None else (
        448 if worker.spec.worker_id == "ori-3d" else 160
    )
    if worker.spec.worker_id == "ori-3d":
        result = generate_cad_candidates(
            worker.model,
            worker.tokenizer,
            prompt,
            max_new_tokens=token_budget,
        )
        if result["solid_valid"] and isinstance(result["plan"], dict):
            return json.dumps(result["plan"], separators=(",", ":"))
        return str(result["text"]).split("Task:", 1)[0].strip()

    worker_prompt = f"Task: {prompt.strip()}\nResult:"
    text, _ = worker.model.generate(
        worker.tokenizer,
        worker_prompt,
        max_new_tokens=token_budget,
        temperature=temperature,
        top_k=top_k,
        repetition_penalty=1.08,
    )
    return text.split("Task:", 1)[0].strip()
