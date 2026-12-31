"""Conservative two-stage continuation training from existing Ori checkpoints.

This script never builds a fresh model or tokenizer. It continues Ori Small
language learning and Ori-specific behavior from its deployed weights, then
promotes a candidate only when held-out quality improves without regression.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import random
import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf

from model import LABELS
from ori_model import OriLMConfig, OriLanguageModel, OriTokenizer
from train_core import TRAINING_DATA, build_stratified_split

try:
    from english_corpus import download_standard_ebook_corpus
except ImportError:
    from tensorflow_core.english_corpus import download_standard_ebook_corpus

try:
    from mentor_review import review_candidate_outputs
except ImportError:
    from tensorflow_core.mentor_review import review_candidate_outputs

try:
    from chat_protocol import response_looks_usable
except ImportError:
    from tensorflow_core.chat_protocol import response_looks_usable

try:
    from training_data_utils import (
        filter_small_prompt_sets,
        generation_quality_improved,
        balanced_replay_count,
        oversample_mentor_texts,
        split_small_evaluation_rows,
        validate_small_learning_rate,
    )
except ImportError:
    from tensorflow_core.training_data_utils import (
        filter_small_prompt_sets,
        generation_quality_improved,
        balanced_replay_count,
        oversample_mentor_texts,
        split_small_evaluation_rows,
        validate_small_learning_rate,
    )


class MaskedCausalLoss(tf.keras.losses.Loss):
    def __init__(self, pad_id: int):
        super().__init__()
        self.pad_id = pad_id

    def call(self, y_true, y_pred):
        losses = tf.keras.losses.sparse_categorical_crossentropy(
            y_true, y_pred, from_logits=True
        )
        mask = tf.cast(tf.not_equal(y_true, self.pad_id), losses.dtype)
        return tf.reduce_sum(losses * mask) / tf.maximum(
            tf.reduce_sum(mask), 1.0
        )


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
    if not rows:
        raise ValueError(f"{path} is empty.")
    return rows


def load_small_texts(path: Path) -> list[str]:
    texts: list[str] = []
    seen: set[str] = set()
    for row in read_jsonl(path):
        if isinstance(row.get("text"), str):
            value = row["text"].strip()
        elif isinstance(row.get("input"), str) and isinstance(row.get("response"), str):
            value = f"User: {row['input'].strip()} Ori: {row['response'].strip()}"
        else:
            raise ValueError(f"{path} rows need text or input+response fields.")
        if " Ori:" not in value:
            raise ValueError(f"Training row must contain an ' Ori:' response marker: {value[:80]!r}")
        key = " ".join(value.split()).casefold()
        if key and key not in seen:
            seen.add(key)
            texts.append(value)
    if not texts:
        raise ValueError(f"{path} contains no usable Ori examples.")
    return texts


def load_core_examples(path: Path) -> tuple[list[str], list[int]]:
    label_ids = {label: index for index, label in enumerate(LABELS)}
    texts: list[str] = []
    labels: list[int] = []
    seen: set[tuple[str, str]] = set()
    for row in read_jsonl(path):
        label = row.get("label")
        value = row.get("text")
        if label not in label_ids or not isinstance(value, str) or not value.strip():
            raise ValueError(f"{path} rows need a known label and non-empty text.")
        key = (label, " ".join(value.split()).casefold())
        if key in seen:
            continue
        seen.add(key)
        texts.append(value.strip())
        labels.append(label_ids[label])
    if not texts:
        raise ValueError(f"{path} contains no usable Core examples.")
    return texts, labels


def make_lm_arrays(
    texts: list[str],
    tokenizer: OriTokenizer,
    context: int,
) -> tuple[np.ndarray, np.ndarray]:
    pad = tokenizer.vocab["<pad>"]
    inputs: list[list[int]] = []
    targets: list[list[int]] = []
    for text in texts:
        split_at = text.find(" Ori:")
        if split_at < 0:
            continue
        prefix = text[: split_at + len(" Ori:")]
        response = text[split_at + len(" Ori:"):].strip()
        if not response:
            continue

        prefix_ids = tokenizer.encode(prefix, add_bos=True, add_eos=False)
        response_ids = tokenizer.encode(response, add_bos=False, add_eos=True)
        if len(prefix_ids) >= context:
            prefix_ids = prefix_ids[-(context - 2):]
        ids = (prefix_ids + response_ids)[: context + 1]
        if len(ids) < 3 or len(ids) <= len(prefix_ids):
            continue

        x = ids[:-1]
        y = ids[1:]
        response_start = len(prefix_ids)
        for index in range(len(y)):
            if index + 1 < response_start:
                y[index] = pad

        x += [pad] * (context - len(x))
        y += [pad] * (context - len(y))
        inputs.append(x[:context])
        targets.append(y[:context])

    if not inputs:
        raise ValueError("No usable token sequences were created.")
    return np.asarray(inputs, dtype=np.int32), np.asarray(targets, dtype=np.int32)



def make_document_arrays(
    texts: list[str],
    tokenizer: OriTokenizer,
    context: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Pack complete document text into overlapping causal-LM windows."""
    pad = tokenizer.vocab["<pad>"]
    stream: list[int] = []
    for text in texts:
        stream.extend(tokenizer.encode(text, add_bos=False, add_eos=True))

    inputs: list[list[int]] = []
    targets: list[list[int]] = []
    stride = max(32, context // 2)
    for start in range(0, max(0, len(stream) - 1), stride):
        chunk = stream[start : start + context + 1]
        if len(chunk) < 3:
            continue
        x = chunk[:-1]
        y = chunk[1:]
        if len(x) < context:
            x += [pad] * (context - len(x))
            y += [pad] * (context - len(y))
        inputs.append(x[:context])
        targets.append(y[:context])

    if not inputs:
        raise ValueError("No usable English continuation sequences were created.")
    return np.asarray(inputs, dtype=np.int32), np.asarray(targets, dtype=np.int32)


def lm_eval_loss(
    model: OriLanguageModel,
    x: np.ndarray,
    y: np.ndarray,
    pad_id: int,
) -> float:
    logits = model(tf.convert_to_tensor(x), training=False)
    losses = tf.keras.losses.sparse_categorical_crossentropy(
        y, logits, from_logits=True
    )
    mask = tf.cast(np.not_equal(y, pad_id), losses.dtype)
    denominator = tf.maximum(tf.reduce_sum(mask), 1.0)
    return float((tf.reduce_sum(losses * mask) / denominator).numpy())



def generation_quality(
    model: OriLanguageModel,
    tokenizer: OriTokenizer,
    evaluation_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Score held-out answers with the same sampling settings as production chat."""
    # Reset the random stream before each baseline/candidate pass so both
    # checkpoints receive the same reproducible sampling sequence.
    tf.random.set_seed(43)
    scores: list[float] = []
    usable_count = 0
    details: list[dict[str, Any]] = []

    total_rows = len(evaluation_rows)
    for index, row in enumerate(evaluation_rows, start=1):
        prompt = str(row["prompt"]).strip()
        expected = str(row["expected"]).strip()
        generated, finish_reason = model.generate(
            tokenizer,
            f"User: {prompt} Ori:",
            max_new_tokens=80,
            temperature=0.2,
            top_k=20,
        )
        output_words = re.findall(r"[a-z0-9]+", generated.casefold())
        expected_words = re.findall(r"[a-z0-9]+", expected.casefold())
        output_counts = Counter(output_words)
        expected_counts = Counter(expected_words)
        overlap = sum((output_counts & expected_counts).values())
        precision = overlap / max(len(output_words), 1)
        recall = overlap / max(len(expected_words), 1)
        f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0

        # Match production chat's response filter so the held-out gate does
        # not count text as usable when the live API would reject it.
        usable = response_looks_usable(generated)
        usable_count += int(usable)
        scores.append(f1)
        details.append({
            "prompt": prompt,
            "expected": expected[:500],
            "generated": generated[:500],
            "token_f1": f1,
            "usable": usable,
            "finish_reason": finish_reason,
        })
        if index % 10 == 0 or index == total_rows:
            print(
                f"Held-out generation evaluation: {index}/{total_rows} prompts completed.",
                flush=True,
            )

    count = len(details)
    return {
        "examples": count,
        "mean_word_f1": sum(scores) / max(count, 1),
        "usable_rate": usable_count / max(count, 1),
        "details": details,
    }


def train_small(
    base_dir: Path,
    output_dir: Path,
    training_data: Path,
    replay_data: Path,
    evaluation_data: Path,
    *,
    epochs: int,
    english_epochs: int,
    english_max_chars: int,
    batch_size: int,
    seed: int,
    learning_rate: float,
    require_mentor_improvement: bool = False,
    mentor_training_data: Path | None = None,
    mentor_repeat_factor: int = 1,
) -> dict[str, Any]:
    required = [
        base_dir / "config.json",
        base_dir / "ori_tokenizer.model",
        base_dir / "model.weights.h5",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Existing Ori Small checkpoint is incomplete: " + ", ".join(missing))
    if output_dir.exists():
        raise FileExistsError(f"Candidate output already exists: {output_dir}")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(base_dir, output_dir)

    config = OriLMConfig(**json.loads(required[0].read_text(encoding="utf-8")))
    tokenizer = OriTokenizer.load(required[1])
    model = OriLanguageModel(config, name="ori_language_model")
    model(tf.zeros((1, min(2, config.context_length)), dtype=tf.int32))
    model.load_weights(required[2])

    context = min(128, config.context_length)
    eval_rows = read_jsonl(evaluation_data)
    language_eval_rows, orchestration_eval_rows = split_small_evaluation_rows(eval_rows)
    raw_new_texts = load_small_texts(training_data)
    raw_old_texts = load_small_texts(replay_data)
    new_texts, old_texts, filtering_stats = filter_small_prompt_sets(
        raw_new_texts,
        raw_old_texts,
        eval_rows,
    )
    mentor_texts: list[str] = []
    mentor_filtering_stats = {
        "new_examples_removed_for_eval_overlap": 0,
        "new_examples_removed_for_duplicate_prompt": 0,
        "replay_examples_removed_for_eval_overlap": 0,
        "replay_examples_removed_for_duplicate_prompt": 0,
    }
    if mentor_training_data is not None:
        raw_mentor_texts = load_small_texts(mentor_training_data)
        mentor_texts, _, mentor_filtering_stats = filter_small_prompt_sets(
            raw_mentor_texts,
            [],
            eval_rows,
        )
        accepted_new_texts = set(new_texts)
        mentor_texts = [
            text for text in mentor_texts if text in accepted_new_texts
        ]
        if not mentor_texts:
            raise ValueError(
                "No Small B mentor examples remain after held-out and training-set filtering."
            )
    applied_mentor_repeat_factor = (
        mentor_repeat_factor if mentor_training_data is not None else 1
    )
    if not new_texts:
        raise ValueError(
            "No Ori Small training examples remain after removing held-out "
            "evaluation prompts and duplicate prompt targets."
        )

    english_texts: list[str] = []
    english_x = np.empty((0, context), dtype=np.int32)
    english_y = np.empty((0, context), dtype=np.int32)
    english_history = None
    if english_epochs > 0:
        english_texts = download_standard_ebook_corpus(max_chars=english_max_chars)
        english_x, english_y = make_document_arrays(english_texts, tokenizer, context)

    replay_count = balanced_replay_count(len(new_texts), len(old_texts))
    replay = random.Random(seed).sample(old_texts, replay_count)
    training_texts, mentor_examples_repeated = oversample_mentor_texts(
        new_texts + replay,
        mentor_texts,
        repeat_factor=applied_mentor_repeat_factor,
    )
    ori_x, ori_y = make_lm_arrays(training_texts, tokenizer, context)

    eval_texts: list[str] = []
    for row in language_eval_rows:
        prompt = row.get("prompt")
        expected = row.get("expected")
        if not isinstance(prompt, str) or not isinstance(expected, str):
            raise ValueError("Ori evaluation rows need prompt and expected strings.")
        eval_texts.append(f"User: {prompt.strip()} Ori: {expected.strip()}")
    eval_x, eval_y = make_lm_arrays(eval_texts, tokenizer, context)

    baseline_loss = lm_eval_loss(model, eval_x, eval_y, config.pad_id)
    baseline_generation = generation_quality(model, tokenizer, language_eval_rows)
    greeting_eval_rows = [
        row for row in language_eval_rows
        if row.get("evaluation_group") == "greeting"
    ]
    baseline_greeting_generation = (
        generation_quality(model, tokenizer, greeting_eval_rows)
        if greeting_eval_rows else None
    )
    mentor_eval_rows = [
        row for row in language_eval_rows
        if row.get("evaluation_group") == "mentor"
    ]
    baseline_mentor_generation = (
        generation_quality(model, tokenizer, mentor_eval_rows)
        if mentor_eval_rows else None
    )

    english_characters = sum(map(len, english_texts))
    if english_epochs > 0:
        print(
            f"Stage 1/2: continuing English learning on {len(english_x)} windows "
            f"from {len(english_texts)} clean passages ({english_characters:,} "
            f"characters) for {english_epochs} epochs."
        )
        model.compile(
            optimizer=tf.keras.optimizers.AdamW(
                learning_rate=2e-6,
                weight_decay=1e-5,
                clipnorm=0.5,
            ),
            loss=MaskedCausalLoss(config.pad_id),
        )
        english_history = model.fit(
            english_x,
            english_y,
            batch_size=batch_size,
            epochs=english_epochs,
            shuffle=True,
            verbose=2,
        )
    else:
        print("Stage 1/2 skipped: English-literature continuation is disabled for this Ori-focused run.")

    # English replay is optional. An Ori-focused run uses only supervised Ori
    # examples plus balanced Ori replay, avoiding unrelated literary text.
    english_replay_count = min(len(ori_x), len(english_x))
    if english_replay_count:
        english_indices = random.Random(seed + 1).sample(
            range(len(english_x)), english_replay_count
        )
        train_x = np.concatenate([ori_x, english_x[english_indices]], axis=0)
        train_y = np.concatenate([ori_y, english_y[english_indices]], axis=0)
    else:
        train_x, train_y = ori_x, ori_y

    print(
        f"Stage 2/2: Ori-specific learning on {len(ori_x)} supervised/replay "
        f"sequences plus {english_replay_count} English replay sequences "
        f"for {epochs} epochs."
    )
    model.compile(
        optimizer=tf.keras.optimizers.AdamW(
            learning_rate=learning_rate,
            weight_decay=1e-5,
            clipnorm=0.5,
        ),
        loss=MaskedCausalLoss(config.pad_id),
    )
    history = model.fit(
        train_x,
        train_y,
        batch_size=batch_size,
        epochs=epochs,
        shuffle=True,
        verbose=2,
    )
    candidate_loss = lm_eval_loss(model, eval_x, eval_y, config.pad_id)
    candidate_generation = generation_quality(model, tokenizer, language_eval_rows)
    candidate_greeting_generation = (
        generation_quality(model, tokenizer, greeting_eval_rows)
        if greeting_eval_rows else None
    )
    candidate_mentor_generation = (
        generation_quality(model, tokenizer, mentor_eval_rows)
        if mentor_eval_rows else None
    )
    mentor_generation_improved = (
        generation_quality_improved(
            baseline_mentor_generation,
            candidate_mentor_generation,
        )
        if mentor_eval_rows else not require_mentor_improvement
    )
    greeting_generation_improved = (
        generation_quality_improved(
            baseline_greeting_generation,
            candidate_greeting_generation,
        )
        if greeting_eval_rows else True
    )
    # The optional mentor only reviews weak candidate answers for the report.
    # Its feedback never enters training tensors or the checkpoint acceptance gate.
    mentor_review = review_candidate_outputs(candidate_generation["details"])

    generation_improved = generation_quality_improved(
        baseline_generation,
        candidate_generation,
    )
    accepted = (
        np.isfinite(candidate_loss)
        and np.isfinite(baseline_loss)
        and candidate_loss < baseline_loss
        and generation_improved
        and greeting_generation_improved
        and (mentor_generation_improved or not require_mentor_improvement)
    )
    if accepted:
        model.save_weights(output_dir / "model.weights.h5")

    return {
        "model": "ori-small",
        "started_from_existing_weights": True,
        "tokenizer_rebuilt": False,
        "english_source": (
            "Standard Ebooks public-domain editions; CC0 contribution metadata verified"
            if english_epochs > 0 else "disabled for Ori-focused continuation"
        ),
        "english_continuation_enabled": english_epochs > 0,
        "english_passages": len(english_texts),
        "english_characters": english_characters,
        "english_training_windows": int(len(english_x)),
        "english_epochs_completed": (
            len(english_history.history.get("loss", []))
            if english_history is not None else 0
        ),
        "english_final_training_loss": (
            float(english_history.history["loss"][-1])
            if english_history is not None else None
        ),
        "english_learning_rate": 2e-6 if english_epochs > 0 else None,
        "new_examples_before_leakage_filter": len(raw_new_texts),
        "new_examples": len(new_texts),
        "replay_examples_before_leakage_filter": len(raw_old_texts),
        "replay_examples": replay_count,
        "replay_to_new_ratio": replay_count / max(len(new_texts), 1),
        "mentor_training_examples": len(mentor_texts),
        "mentor_training_repeat_factor": applied_mentor_repeat_factor,
        "mentor_training_extra_repeats": mentor_examples_repeated,
        "mentor_training_filtering": mentor_filtering_stats,
        "ori_supervised_sequences": int(len(ori_x)),
        "english_replay_sequences": int(english_replay_count),
        "english_replay_to_ori_sequence_ratio": english_replay_count / max(len(ori_x), 1),
        "training_sequences": int(len(train_x)),
        "learning_rate": learning_rate,
        "training_data_filter": filtering_stats,
        "sequence_length": context,
        "ori_epochs_completed": len(history.history.get("loss", [])),
        "epochs_completed": (
            (len(english_history.history.get("loss", [])) if english_history is not None else 0)
            + len(history.history.get("loss", []))
        ),
        "evaluation_scope": {
            "language_examples_used_for_loss_and_generation_gate": len(language_eval_rows),
            "orchestration_examples_held_out_but_excluded_from_language_gate": len(orchestration_eval_rows),
            "orchestration_prompts": [str(row.get("prompt", "")) for row in orchestration_eval_rows],
        },
        "baseline_eval_loss": baseline_loss,
        "candidate_eval_loss": candidate_loss,
        "baseline_generation_quality": baseline_generation,
        "candidate_generation_quality": candidate_generation,
        "greeting_evaluation_examples": len(greeting_eval_rows),
        "baseline_greeting_generation_quality": baseline_greeting_generation,
        "candidate_greeting_generation_quality": candidate_greeting_generation,
        "greeting_generation_improved": bool(greeting_generation_improved),
        "mentor_evaluation_examples": len(mentor_eval_rows),
        "baseline_mentor_generation_quality": baseline_mentor_generation,
        "candidate_mentor_generation_quality": candidate_mentor_generation,
        "mentor_generation_improved": bool(mentor_generation_improved),
        "mentor_generation_required_for_acceptance": bool(require_mentor_improvement),
        "mentor_review": mentor_review,
        "mentor_feedback_affects_checkpoint_acceptance": False,
        "generation_evaluation": {
            "max_new_tokens": 80,
            "temperature": 0.2,
            "top_k": 20,
            "seed": 43,
            "usable_rate_must_not_regress": True,
        },
        "generation_quality_improved": bool(generation_improved),
        "accepted": bool(accepted),
    }



def train_core(
    base_path: Path,
    output_path: Path,
    training_data: Path,
    evaluation_data: Path,
    *,
    epochs: int,
    batch_size: int,
) -> dict[str, Any]:
    if not base_path.is_file():
        raise FileNotFoundError(f"Existing Ori Core checkpoint not found: {base_path}")
    if output_path.exists():
        raise FileExistsError(f"Candidate Core output already exists: {output_path}")

    train_texts, train_labels, val_texts, val_labels = build_stratified_split(0.2)
    new_texts, new_labels = load_core_examples(training_data)
    held_out_texts, held_out_labels = load_core_examples(evaluation_data)

    training_prompts = {" ".join(text.split()).casefold() for text in new_texts}
    held_out_prompts = {" ".join(text.split()).casefold() for text in held_out_texts}
    overlap = training_prompts.intersection(held_out_prompts)
    if overlap:
        raise ValueError(
            "Ori Core incremental evaluation must be held out from training; "
            f"found {len(overlap)} overlapping prompts."
        )

    x_train = tf.constant(train_texts + new_texts)
    y_train = tf.constant(train_labels + new_labels, dtype=tf.int32)
    x_val = tf.constant(val_texts + held_out_texts)
    y_val = tf.constant(val_labels + held_out_labels, dtype=tf.int32)
    x_incremental_eval = tf.constant(held_out_texts)
    y_incremental_eval = tf.constant(held_out_labels, dtype=tf.int32)

    model = tf.keras.models.load_model(base_path, compile=False)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    baseline_loss, baseline_accuracy = model.evaluate(
        x_val, y_val, verbose=0
    )
    baseline_incremental_loss, baseline_incremental_accuracy = model.evaluate(
        x_incremental_eval, y_incremental_eval, verbose=0
    )
    history = model.fit(
        x_train,
        y_train,
        batch_size=batch_size,
        epochs=epochs,
        shuffle=True,
        validation_data=(x_val, y_val),
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=1,
                restore_best_weights=True,
            )
        ],
        verbose=2,
    )
    candidate_loss, candidate_accuracy = model.evaluate(
        x_val, y_val, verbose=0
    )
    candidate_incremental_loss, candidate_incremental_accuracy = model.evaluate(
        x_incremental_eval, y_incremental_eval, verbose=0
    )
    accepted = (
        np.isfinite(candidate_loss)
        and np.isfinite(candidate_incremental_loss)
        and candidate_accuracy >= baseline_accuracy
        and candidate_incremental_accuracy >= baseline_incremental_accuracy
        and candidate_loss < baseline_loss
        and candidate_incremental_loss <= baseline_incremental_loss
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if accepted:
        model.save(output_path, include_optimizer=False)
    else:
        shutil.copy2(base_path, output_path)

    return {
        "model": "ori-core",
        "started_from_existing_weights": True,
        "vocabulary_rebuilt": False,
        "new_examples": len(new_texts),
        "held_out_incremental_examples": len(held_out_texts),
        "validation_examples_including_incremental": len(val_texts) + len(held_out_texts),
        "epochs_completed": len(history.history.get("loss", [])),
        "baseline_validation_loss": float(baseline_loss),
        "candidate_validation_loss": float(candidate_loss),
        "baseline_validation_accuracy": float(baseline_accuracy),
        "candidate_validation_accuracy": float(candidate_accuracy),
        "baseline_incremental_eval_loss": float(baseline_incremental_loss),
        "candidate_incremental_eval_loss": float(candidate_incremental_loss),
        "baseline_incremental_eval_accuracy": float(baseline_incremental_accuracy),
        "candidate_incremental_eval_accuracy": float(candidate_incremental_accuracy),
        "accepted": bool(accepted),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune saved Ori checkpoints without rebuilding either model."
    )
    parser.add_argument("--core-input", required=True)
    parser.add_argument("--core-output", required=True)
    parser.add_argument("--small-input-dir", required=True)
    parser.add_argument("--small-output-dir", required=True)
    parser.add_argument("--core-data", default="tensorflow_core/data/ori_core_incremental.jsonl")
    parser.add_argument("--core-eval-data", default="tensorflow_core/data/ori_core_eval_incremental.jsonl")
    parser.add_argument("--small-data", default="tensorflow_core/data/ori_small_incremental.jsonl")
    parser.add_argument("--small-replay-data", default="tensorflow_core/data/ori_training_expanded.jsonl")
    parser.add_argument("--small-eval-data", default="tensorflow_core/data/ori_eval_expanded.jsonl")
    parser.add_argument("--core-epochs", type=int, default=1)
    parser.add_argument("--skip-core", action="store_true", help="Fine-tune only Ori Small and leave Ori Core unchanged.")
    parser.add_argument("--skip-small", action="store_true", help="Fine-tune only Ori Core and leave Ori Small unchanged.")
    parser.add_argument("--small-epochs", type=int, default=4)
    parser.add_argument("--small-english-epochs", type=int, default=3)
    parser.add_argument("--small-english-max-chars", type=int, default=500_000)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument(
        "--small-learning-rate",
        type=float,
        default=5e-6,
        help="Conservative Ori Small learning rate (1e-7 through 5e-6).",
    )
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--summary", required=True)
    args = parser.parse_args()

    if args.skip_core and args.skip_small:
        raise ValueError("At least one Ori model must be selected for continuation.")
    if not args.skip_core and not 1 <= args.core_epochs <= 2:
        raise ValueError("Ori Core continuation is limited to 1-2 epochs.")
    if not args.skip_small and not 1 <= args.small_epochs <= 4:
        raise ValueError("Ori Small continuation is limited to 1-4 epochs.")
    if not args.skip_small and not 0 <= args.small_english_epochs <= 4:
        raise ValueError("English continuation must be disabled (0) or limited to 1-4 epochs.")
    if (
        not args.skip_small
        and args.small_english_epochs > 0
        and not 50_000 <= args.small_english_max_chars <= 1_000_000
    ):
        raise ValueError("Enabled English continuation corpus must be between 50,000 and 1,000,000 characters.")
    if not 1 <= args.batch_size <= 4:
        raise ValueError("Incremental fine-tuning batch size must be between 1 and 4.")
    small_learning_rate = validate_small_learning_rate(args.small_learning_rate)

    random.seed(args.seed)
    tf.keras.utils.set_random_seed(args.seed)

    core_result = None
    if not args.skip_core:
        core_result = train_core(
            Path(args.core_input),
            Path(args.core_output),
            Path(args.core_data),
            Path(args.core_eval_data),
            epochs=args.core_epochs,
            batch_size=args.batch_size,
        )
    small_result = None
    if not args.skip_small:
        small_result = train_small(
            Path(args.small_input_dir),
            Path(args.small_output_dir),
            Path(args.small_data),
            Path(args.small_replay_data),
            Path(args.small_eval_data),
            epochs=args.small_epochs,
            english_epochs=args.small_english_epochs,
            english_max_chars=args.small_english_max_chars,
            batch_size=args.batch_size,
            seed=args.seed,
            learning_rate=small_learning_rate,
        )

    report = {
        "strategy": "incremental-fine-tuning-from-existing-checkpoints",
        "full_retraining": False,
        "core_trained": not args.skip_core,
        "small_trained": not args.skip_small,
        "core": core_result,
        "small": small_result,
    }
    summary = Path(args.summary)
    summary.parent.mkdir(parents=True, exist_ok=True)
    summary.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
