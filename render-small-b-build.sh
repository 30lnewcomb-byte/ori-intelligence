#!/usr/bin/env bash
set -euo pipefail
export PYTHONUNBUFFERED=1

cd "$(dirname "$0")"

CACHE_ROOT="${XDG_CACHE_HOME:-/opt/render/project/.cache}/ori-small-b"
CACHE_DIR="${CACHE_ROOT}/ori-small-b-v1"
MODEL_DIR="artifacts/ori-small-b"
SOURCE_URL="${ORI_SMALL_B_SOURCE_URL:-}"
TRANSFER_TOKEN="${ORI_SMALL_B_TRANSFER_SECRET:-${ORI_SMALL_B_TRANSFER_TOKEN:-}}"

echo "Installing Ori Small B runtime dependencies..."
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

mkdir -p artifacts

checkpoint_complete() {
  [[ -s "${MODEL_DIR}/config.json" \
      && -s "${MODEL_DIR}/ori_tokenizer.model" \
      && -s "${MODEL_DIR}/model.weights.h5" ]]
}

cache_complete() {
  [[ -s "${CACHE_DIR}/config.json" \
      && -s "${CACHE_DIR}/ori_tokenizer.model" \
      && -s "${CACHE_DIR}/model.weights.h5" ]]
}

if cache_complete; then
  echo "Restoring the independent Ori Small B checkpoint from this service's build cache."
  rm -rf "${MODEL_DIR}"
  mkdir -p artifacts
  cp -a "${CACHE_DIR}" "${MODEL_DIR}"
elif checkpoint_complete; then
  echo "Small B artifacts already exist in the build workspace."
else
  if [[ -z "${SOURCE_URL}" || -z "${TRANSFER_TOKEN}" ]]; then
    echo "ERROR: First Small B bootstrap requires ORI_SMALL_B_SOURCE_URL and ORI_SMALL_B_TRANSFER_TOKEN."
    exit 1
  fi

  TEMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/ori-small-b.XXXXXX")"
  trap 'rm -rf "${TEMP_DIR}"' EXIT

  echo "Requesting the protected Ori Small A checkpoint for one-time expansion..."
  curl --fail --silent --show-error \
    --connect-timeout 15 --max-time 180 \
    -H "X-ORI-TRANSFER-TOKEN: ${TRANSFER_TOKEN}" \
    "${SOURCE_URL}" \
    --output "${TEMP_DIR}/small-a-artifacts.zip"

  ARCHIVE_PATH="${TEMP_DIR}/small-a-artifacts.zip" \
  DESTINATION_PATH="${TEMP_DIR}/small-a" \
  python - <<'PY'
import os
import pathlib
import sys
import zipfile

archive = pathlib.Path(os.environ["ARCHIVE_PATH"])
destination = pathlib.Path(os.environ["DESTINATION_PATH"])
with zipfile.ZipFile(archive) as bundle:
    names = set(bundle.namelist())
    required = {"config.json", "ori_tokenizer.model", "model.weights.h5"}
    if not required.issubset(names):
        raise SystemExit("Protected Small A archive is missing required model artifacts.")
    for name in required:
        info = bundle.getinfo(name)
        if info.file_size > 100_000_000:
            raise SystemExit(f"Unexpectedly large model artifact: {name}")
    bundle.extractall(destination, members=[bundle.getinfo(name) for name in required])
PY

  echo "Expanding Small A into an independent five-block Small B checkpoint..."
  python tensorflow_core/expand_small_checkpoint.py \
    --input-dir "${TEMP_DIR}/small-a" \
    --output-dir "${MODEL_DIR}" \
    --target-layers 5

  checkpoint_complete || {
    echo "ERROR: Small B checkpoint expansion did not produce all required files."
    exit 1
  }

  mkdir -p "${CACHE_DIR}"
  rm -rf "${CACHE_DIR:?}/"*
  cp -a "${MODEL_DIR}/." "${CACHE_DIR}/"
  echo "Small B bootstrap checkpoint cached independently."
fi


checkpoint_complete || {
  echo "ERROR: Ori Small B artifacts are incomplete."
  exit 1
}

# Optional one-shot continuation. Revision markers live beside this worker's
# own build cache so later code-only deployments do not repeat training.
FINE_TUNE_REVISION="${ORI_SMALL_B_FINE_TUNE_REVISION:-}"
if [[ -n "$FINE_TUNE_REVISION" ]]; then
  if [[ ! "$FINE_TUNE_REVISION" =~ ^[A-Za-z0-9._-]{1,64}$ ]]; then
    echo "ERROR: ORI_SMALL_B_FINE_TUNE_REVISION must be 1-64 safe characters."
    exit 1
  fi

  FINE_TUNE_MARKER="${CACHE_ROOT}/fine-tune/$FINE_TUNE_REVISION.done"
  FINE_TUNE_REJECTED="$FINE_TUNE_MARKER.rejected"
  if [[ -f "$FINE_TUNE_MARKER" ]]; then
    echo "Small B fine-tune revision $FINE_TUNE_REVISION already completed; skipping."
  elif [[ -f "$FINE_TUNE_REJECTED" ]]; then
    echo "Small B fine-tune revision $FINE_TUNE_REVISION previously failed quality gates; skipping."
  else
    TRAIN_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/ori-small-b-finetune.XXXXXX")"
    trap 'rm -rf "$TRAIN_ROOT"' EXIT
    SMALL_TRAINING_DATA="$TRAIN_ROOT/ori-small-b-training.jsonl"
    CANDIDATE_DIR="$TRAIN_ROOT/candidate"
    SUMMARY_PATH="$TRAIN_ROOT/summary.json"

    # Prompt filtering keeps the first canonical prompt, so put the most
    # specialized and recently curated answers first. This preserves the
    # dedicated greeting examples and latest curated responses on collisions.
    SMALL_B_EVALUATION_DATA="$TRAIN_ROOT/ori-small-b-evaluation.jsonl"

    # Mentor examples have priority in B's own training set. The benchmark is
    # appended only to B's evaluation file; Small A never sees these rows.
    cat tensorflow_core/data/ori_small_b_mentor_training.jsonl > "$SMALL_TRAINING_DATA"
    cat tensorflow_core/data/ori_small_greeting_training.jsonl >> "$SMALL_TRAINING_DATA"
    cat tensorflow_core/data/ori_small_curated_v4.jsonl >> "$SMALL_TRAINING_DATA"
    cat tensorflow_core/data/ori_small_curated_v3.jsonl >> "$SMALL_TRAINING_DATA"
    cat tensorflow_core/data/ori_small_curated_v2.jsonl >> "$SMALL_TRAINING_DATA"
    cat tensorflow_core/data/ori_small_incremental.jsonl >> "$SMALL_TRAINING_DATA"
    cat tensorflow_core/data/ori_eval_expanded.jsonl > "$SMALL_B_EVALUATION_DATA"
    cat tensorflow_core/data/ori_small_b_mentor_eval.jsonl >> "$SMALL_B_EVALUATION_DATA"

    echo "Small B mentor curriculum rows: $(wc -l < tensorflow_core/data/ori_small_b_mentor_training.jsonl); repeat factor: ${ORI_SMALL_B_MENTOR_REPEAT_FACTOR:-3}."
    echo "Small B English continuation: ${ORI_SMALL_B_ENGLISH_EPOCHS:-0} epochs; corpus cap: ${ORI_SMALL_B_ENGLISH_MAX_CHARS:-500000} characters."
    echo "Starting isolated Ori Small B mentor-skill continuation from its own five-layer checkpoint..."
    python -u tensorflow_core/fine_tune_small_b.py \
      --base-dir "$MODEL_DIR" \
      --output-dir "$CANDIDATE_DIR" \
      --training-data "$SMALL_TRAINING_DATA" \
      --replay-data tensorflow_core/data/ori_training_expanded.jsonl \
      --evaluation-data "$SMALL_B_EVALUATION_DATA" \
      --mentor-training-data tensorflow_core/data/ori_small_b_mentor_training.jsonl \
      --mentor-repeat-factor "${ORI_SMALL_B_MENTOR_REPEAT_FACTOR:-3}" \
      --english-epochs "${ORI_SMALL_B_ENGLISH_EPOCHS:-0}" \
      --english-max-chars "${ORI_SMALL_B_ENGLISH_MAX_CHARS:-500000}" \
      --epochs "${ORI_SMALL_B_FINE_TUNE_EPOCHS:-1}" \
      --batch-size "${ORI_SMALL_B_FINE_TUNE_BATCH_SIZE:-2}" \
      --learning-rate "${ORI_SMALL_B_FINE_TUNE_LEARNING_RATE:-2e-6}" \
      --seed 43 \
      --summary "$SUMMARY_PATH"

    ACCEPTED="$(SUMMARY_PATH="$SUMMARY_PATH" python - <<'PY'
import json
import os
from pathlib import Path
report = json.loads(Path(os.environ["SUMMARY_PATH"]).read_text(encoding="utf-8"))
print("true" if report.get("accepted") is True else "false")
PY
)"

    mkdir -p "$(dirname "$FINE_TUNE_MARKER")"
    if [[ "$ACCEPTED" == "true" ]]; then
      echo "Small B candidate passed all held-out quality gates; promoting only Small B."
      cp "$SUMMARY_PATH" "$CANDIDATE_DIR/training_summary.json"
      rm -rf "$MODEL_DIR"
      cp -a "$CANDIDATE_DIR" "$MODEL_DIR"
      mkdir -p "$CACHE_DIR"
      rm -rf "${CACHE_DIR:?}/"*
      cp -a "$MODEL_DIR/." "$CACHE_DIR/"
      printf '%s\n' "$FINE_TUNE_REVISION" > "$FINE_TUNE_MARKER.tmp"
      mv "$FINE_TUNE_MARKER.tmp" "$FINE_TUNE_MARKER"
    else
      echo "Small B candidate did not pass all held-out quality gates; keeping the previous checkpoint unchanged."
      printf '%s\n' "$FINE_TUNE_REVISION" > "$FINE_TUNE_REJECTED.tmp"
      mv "$FINE_TUNE_REJECTED.tmp" "$FINE_TUNE_REJECTED"
    fi

    rm -rf "$TRAIN_ROOT"
    trap - EXIT
  fi
fi

echo "Ori Small B build preparation completed."
