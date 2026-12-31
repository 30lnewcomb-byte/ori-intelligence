"""One-shot, quality-gated continuation training for Ori Small B.

This command always starts from Small B's own five-layer checkpoint. It uses
Ori's held-out language and greeting evaluation gates and never reads or
writes Small A's deployed checkpoint.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def validate_base_checkpoint(base_dir: Path) -> dict[str, Any]:
    """Require a complete, independently saved five-layer Small B checkpoint."""
    required = {
        "config": base_dir / "config.json",
        "tokenizer": base_dir / "ori_tokenizer.model",
        "weights": base_dir / "model.weights.h5",
    }
    missing = [
        str(path) for path in required.values()
        if not path.is_file() or path.stat().st_size == 0
    ]
    if missing:
        raise FileNotFoundError("Small B checkpoint is incomplete: " + ", ".join(missing))

    config = json.loads(required["config"].read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("num_layers") != 5:
        raise ValueError("Independent fine-tuning requires Ori Small B five-layer checkpoint.")
    if not isinstance(config.get("vocab_size"), int) or config["vocab_size"] < 8:
        raise ValueError("Small B checkpoint has an invalid vocabulary size.")
    if not isinstance(config.get("context_length"), int) or config["context_length"] < 8:
        raise ValueError("Small B checkpoint has an invalid context length.")
    return config


def validate_english_continuation(epochs: int, max_chars: int) -> None:
    """Bound optional English-language retention before Ori-specific training."""
    if not 0 <= epochs <= 2:
        raise ValueError("Small B English continuation is limited to 0-2 epochs.")
    if not 50_000 <= max_chars <= 500_000:
        raise ValueError("Small B English corpus size must be between 50,000 and 500,000 characters.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Continue Ori Small B from its own checkpoint with held-out quality gates."
    )
    parser.add_argument("--base-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--training-data", required=True)
    parser.add_argument("--replay-data", required=True)
    parser.add_argument("--evaluation-data", required=True)
    parser.add_argument("--mentor-training-data", required=True)
    parser.add_argument("--mentor-repeat-factor", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--english-epochs", type=int, default=0)
    parser.add_argument("--english-max-chars", type=int, default=500_000)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=2e-6)
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--summary", required=True)
    args = parser.parse_args()

    if not 1 <= args.epochs <= 4:
        raise ValueError("Small B continuation is limited to 1-4 epochs.")
    if not 1 <= args.batch_size <= 4:
        raise ValueError("Small B batch size must be between 1 and 4.")
    if not 1 <= args.mentor_repeat_factor <= 5:
        raise ValueError("Small B mentor repeat factor must be between 1 and 5.")
    validate_english_continuation(args.english_epochs, args.english_max_chars)
    if Path(args.output_dir).resolve() == Path(args.base_dir).resolve():
        raise ValueError("Small B candidate output must be separate from its accepted checkpoint.")

    base_dir = Path(args.base_dir)
    output_dir = Path(args.output_dir)
    config = validate_base_checkpoint(base_dir)
    if output_dir.exists():
        raise FileExistsError(f"Candidate output already exists: {output_dir}")

    # Import TensorFlow only after checkpoint and run configuration validation.
    try:
        from fine_tune_existing import train_small
    except ImportError:
        from tensorflow_core.fine_tune_existing import train_small

    result = train_small(
        base_dir,
        output_dir,
        Path(args.training_data),
        Path(args.replay_data),
        Path(args.evaluation_data),
        epochs=args.epochs,
        english_epochs=args.english_epochs,
        english_max_chars=args.english_max_chars,
        batch_size=args.batch_size,
        seed=args.seed,
        learning_rate=args.learning_rate,
        require_mentor_improvement=True,
        mentor_training_data=Path(args.mentor_training_data),
        mentor_repeat_factor=args.mentor_repeat_factor,
    )

    report = {
        "model": "ori-small-b",
        "architecture_layers": config["num_layers"],
        "started_from_own_checkpoint": True,
        "small_a_checkpoint_modified": False,
        "english_corpus_continuation": bool(result.get("english_continuation_enabled", False)),
        "training_strategy": "optional-english-retention-plus-ori-supervised-continuation-with-replay-and-mentor-skill-curriculum",
        "candidate": result,
        "accepted": bool(result.get("accepted", False)),
    }
    summary_path = Path(args.summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
