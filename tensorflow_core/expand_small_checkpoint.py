"""Expand Ori Small A into a deeper, behavior-preserving Small B checkpoint.

The added Transformer block starts as an exact identity residual block. The
existing token embeddings, position embeddings, four learned blocks, tokenizer,
and output normalization are copied without shape conversion.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import tensorflow as tf

from ori_model import OriLMConfig, OriLanguageModel, OriTokenizer


def _build(config: OriLMConfig) -> OriLanguageModel:
    model = OriLanguageModel(config, name="ori_language_model")
    model(tf.zeros((1, min(2, config.context_length)), dtype=tf.int32))
    return model


def _copy_layer(source, target, label: str) -> None:
    source_weights = source.get_weights()
    target_weights = target.get_weights()
    if len(source_weights) != len(target_weights):
        raise ValueError(f"{label}: weight-count mismatch during checkpoint expansion.")
    for index, (old, new) in enumerate(zip(source_weights, target_weights)):
        if old.shape != new.shape:
            raise ValueError(
                f"{label}: weight {index} shape mismatch: {old.shape} != {new.shape}"
            )
    target.set_weights(source_weights)


def _make_identity_block(block) -> None:
    """Zero each residual branch's final projection so this block is identity."""
    attention_weights = block.attn.get_weights()
    if len(attention_weights) < 2:
        raise RuntimeError("Could not identify MultiHeadAttention output projection weights.")
    attention_weights[-2] = np.zeros_like(attention_weights[-2])
    attention_weights[-1] = np.zeros_like(attention_weights[-1])
    block.attn.set_weights(attention_weights)

    dense_layers = [
        layer for layer in block.ffn.layers
        if isinstance(layer, tf.keras.layers.Dense)
    ]
    if len(dense_layers) < 2:
        raise RuntimeError("Could not identify the Transformer feed-forward output layer.")
    output_projection = dense_layers[-1]
    output_weights = output_projection.get_weights()
    output_projection.set_weights([np.zeros_like(weight) for weight in output_weights])


def expand_checkpoint(input_dir: Path, output_dir: Path, target_layers: int) -> dict:
    required = {
        "config": input_dir / "config.json",
        "tokenizer": input_dir / "ori_tokenizer.model",
        "weights": input_dir / "model.weights.h5",
    }
    missing = [str(path) for path in required.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Small A checkpoint is incomplete: " + ", ".join(missing))
    if output_dir.exists():
        raise FileExistsError(f"Small B output already exists: {output_dir}")

    old_config = OriLMConfig(**json.loads(required["config"].read_text(encoding="utf-8")))
    if old_config.num_layers != 4:
        raise ValueError(f"Expected the accepted four-layer Small A checkpoint, got {old_config.num_layers} layers.")
    if target_layers != 5:
        raise ValueError("This migration currently supports exactly five Transformer layers.")
    tokenizer = OriTokenizer.load(required["tokenizer"])
    if tokenizer.vocab_size != old_config.vocab_size:
        raise ValueError("Small A tokenizer vocabulary does not match its model config.")

    tf.keras.utils.set_random_seed(73)
    old_model = _build(old_config)
    old_model.load_weights(required["weights"])

    new_config = OriLMConfig(**{**old_config.__dict__, "num_layers": target_layers})
    new_model = _build(new_config)

    _copy_layer(old_model.tokens, new_model.tokens, "token embeddings")
    _copy_layer(old_model.positions, new_model.positions, "position embeddings")
    for index in range(old_config.num_layers):
        _copy_layer(old_model.blocks[index], new_model.blocks[index], f"Transformer block {index}")
    _copy_layer(old_model.norm, new_model.norm, "final normalization")
    _make_identity_block(new_model.blocks[-1])

    # Verify that adding the identity block preserves deterministic behavior.
    smoke_prompts = (
        "User: Hi Ori, good evening Ori:",
        "User: Explain what an API does. Ori:",
        "User: What is 12 times 8? Ori:",
    )
    for prompt in smoke_prompts:
        old_text, _ = old_model.generate(
            tokenizer, prompt, max_new_tokens=16, temperature=0.0, top_k=8
        )
        new_text, _ = new_model.generate(
            tokenizer, prompt, max_new_tokens=16, temperature=0.0, top_k=8
        )
        if old_text != new_text:
            raise RuntimeError(
                "Small B identity-block smoke test failed; refusing to write a changed candidate."
            )

    output_dir.mkdir(parents=True, exist_ok=False)
    shutil.copy2(required["tokenizer"], output_dir / "ori_tokenizer.model")
    new_model.save_weights(output_dir / "model.weights.h5")
    (output_dir / "config.json").write_text(
        json.dumps(new_config.__dict__, indent=2), encoding="utf-8"
    )
    summary = {
        "model": "ori-small-b",
        "initialized_from": "ori-small-a",
        "architecture_migration": "four-to-five-transformer-blocks",
        "identity_initialized_added_blocks": 1,
        "tokenizer_rebuilt": False,
        "original_blocks_copied": old_config.num_layers,
        "behavior_preservation_smoke_tests": len(smoke_prompts),
        "independent_training_status": "not-yet-trained",
    }
    source_summary = input_dir / "training_summary.json"
    if source_summary.is_file():
        try:
            prior = json.loads(source_summary.read_text(encoding="utf-8"))
            summary["source_training_summary"] = {
                key: prior.get(key)
                for key in ("training_strategy", "ori_examples", "vocabulary_size")
                if key in prior
            }
        except (OSError, json.JSONDecodeError):
            pass
    (output_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--target-layers", type=int, default=5)
    args = parser.parse_args()
    result = expand_checkpoint(
        Path(args.input_dir), Path(args.output_dir), args.target_layers
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
