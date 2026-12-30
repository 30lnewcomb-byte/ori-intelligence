#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

CACHE_ROOT="${XDG_CACHE_HOME:-/opt/render/project/.cache}/ori-intelligence-models"
CACHE_VERSION="ori-models-v1"
CACHE_DIR="${CACHE_ROOT}/${CACHE_VERSION}"
CORE_MODEL="models/ori_core.keras"
LM_DIR="artifacts/ori-small"

mkdir -p models artifacts

echo "Installing Ori Intelligence runtime dependencies..."
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# Optional one-shot live check of the isolated mentor API. This is deliberately
# non-fatal and never starts training or exposes the service credential.
if [[ "${ORI_MENTOR_SMOKE_TEST:-false}" == "true" ]]; then
  echo "Running one-shot authenticated Ori Mentor inference check..."
  python scripts/mentor_smoke_test.py
fi

# Run the six hand-written mentor quality cases only when explicitly requested.
# This produces advisory benchmark logs only; it never touches training data.
if [[ "${ORI_MENTOR_BENCHMARK:-false}" == "true" ]]; then
  echo "Running the bounded six-case Ori Mentor quality benchmark..."
  python scripts/mentor_quality_benchmark.py
fi

# A full rebuild is intentionally blocked unless a second, explicit safety
# switch is also supplied. Incremental fine-tuning is the normal improvement
# path and never calls the from-scratch trainers.
if [[ "${ORI_TRAIN_MODELS:-false}" == "true" \
      && "${ORI_ALLOW_FULL_REBUILD:-false}" != "true" ]]; then
  echo "ERROR: Full model rebuilding is blocked."
  echo "Use ORI_FINE_TUNE_REVISION to continue from the existing checkpoints."
  echo "A full rebuild requires both ORI_TRAIN_MODELS=true and ORI_ALLOW_FULL_REBUILD=true."
  exit 1
fi

if [[ -n "${ORI_FINE_TUNE_REVISION:-}" \
      && "${ORI_TRAIN_MODELS:-false}" == "true" ]]; then
  echo "ERROR: Incremental fine-tuning and full rebuilding cannot run together."
  exit 1
fi

base_models_cached() {
  [[ -f "${CACHE_DIR}/models/ori_core.keras" \
      && -f "${CACHE_DIR}/artifacts/ori-small/config.json" \
      && -f "${CACHE_DIR}/artifacts/ori-small/ori_tokenizer.model" \
      && -f "${CACHE_DIR}/artifacts/ori-small/model.weights.h5" ]]
}

restore_cached_models() {
  echo "Restoring Ori model artifacts from Render's persistent build cache..."
  mkdir -p models artifacts
  cp "${CACHE_DIR}/models/ori_core.keras" "${CORE_MODEL}"
  rm -rf "${LM_DIR}"
  cp -a "${CACHE_DIR}/artifacts/ori-small" "${LM_DIR}"

  for model_name in ori-coder ori-3d ori-vision; do
    rm -rf "artifacts/${model_name}"
    if [[ -d "${CACHE_DIR}/artifacts/${model_name}" ]]; then
      cp -a "${CACHE_DIR}/artifacts/${model_name}" "artifacts/${model_name}"
    fi
  done
  echo "Cached Ori Core and Ori Small restored."
}

cache_base_models() {
  echo "Saving base model artifacts into Render's build cache..."
  mkdir -p "${CACHE_DIR}/models" "${CACHE_DIR}/artifacts"
  cp "${CORE_MODEL}" "${CACHE_DIR}/models/ori_core.keras"
  rm -rf "${CACHE_DIR}/artifacts/ori-small"
  cp -a "${LM_DIR}" "${CACHE_DIR}/artifacts/ori-small"
}

worker_artifacts_complete() {
  local model_name="$1"
  [[ -f "${CACHE_DIR}/artifacts/${model_name}/config.json" \
      && -f "${CACHE_DIR}/artifacts/${model_name}/ori_tokenizer.model" \
      && -f "${CACHE_DIR}/artifacts/${model_name}/model.weights.h5" ]]
}

cache_specialist_models() {
  echo "Saving specialist worker artifacts into Render's build cache..."
  mkdir -p "${CACHE_DIR}/artifacts"
  local selected="${ORI_SPECIALIST_WORKER:-coder}"
  local required=""
  case "$selected" in
    coder) required="ori-coder" ;;
    3d) required="ori-3d" ;;
    all) required="ori-coder" ;;
    *) echo "ERROR: Unsupported ORI_SPECIALIST_WORKER: $selected"; exit 1 ;;
  esac

  for model_name in ori-coder ori-3d; do
    if [[ ! -f "artifacts/${model_name}/config.json" \
          || ! -f "artifacts/${model_name}/ori_tokenizer.model" \
          || ! -f "artifacts/${model_name}/model.weights.h5" ]]; then
      if [[ "$required" == "$model_name" || "$required" == "all" ]]; then
        echo "ERROR: Required ${model_name} training did not produce a complete artifact set."
        exit 1
      fi
      echo "Optional ${model_name} artifacts are not present; leaving that worker unavailable."
      continue
    fi
    rm -rf "${CACHE_DIR}/artifacts/${model_name}"
    cp -a "artifacts/${model_name}" "${CACHE_DIR}/artifacts/${model_name}"
  done
}

if base_models_cached; then
  restore_cached_models
elif [[ "${ORI_TRAIN_MODELS:-false}" != "true" ]]; then
  echo "ERROR: No cached Core/Ori Small models are available."
  echo "Restore the artifacts or deliberately authorize a full rebuild."
  exit 1
fi

# This old path remains available only behind the two-switch guard above.
# It is not the recommended way to improve an existing model.
if [[ "${ORI_TRAIN_MODELS:-false}" == "true" ]]; then
  echo "Explicitly authorized full rebuild: training Core and Ori Small from scratch..."
  python tensorflow_core/train_core.py \
    --output "${CORE_MODEL}" \
    --epochs "${ORI_CORE_EPOCHS:-30}" \
    --batch-size 8 \
    --validation-split 0.2

  python tensorflow_core/train_ori.py \
    --data tensorflow_core/data/ori_training_expanded.jsonl \
    --output "${LM_DIR}" \
    --epochs "${ORI_SMALL_EPOCHS:-20}" \
    --batch-size 8 \
    --validation-split 0.2

  cache_base_models
fi

# Fine-tune an exact revision once. The marker lives beside the cached model
# artifacts, so leaving the environment variable set will not repeat training
# on every subsequent code deployment.
if [[ -n "${ORI_FINE_TUNE_REVISION:-}" ]]; then
  if [[ ! "${ORI_FINE_TUNE_REVISION}" =~ ^[A-Za-z0-9._-]{1,64}$ ]]; then
    echo "ERROR: ORI_FINE_TUNE_REVISION must be 1-64 letters, numbers, dots, underscores, or hyphens."
    exit 1
  fi

  FINE_TUNE_MARKER="${CACHE_DIR}/fine-tune/${ORI_FINE_TUNE_REVISION}.done"
  if [[ -f "${FINE_TUNE_MARKER}" ]]; then
    echo "Fine-tune revision ${ORI_FINE_TUNE_REVISION} was already processed; skipping training."
  else
    echo "Preparing one-shot incremental fine-tuning from the cached checkpoints..."
    CANDIDATE_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/ori-finetune.XXXXXX")"
    trap 'rm -rf "${CANDIDATE_ROOT}"' EXIT

    FINE_TUNE_EXTRA_ARGS=()
    if [[ "${ORI_FINE_TUNE_SMALL_ONLY:-false}" == "true" \
          && "${ORI_FINE_TUNE_CORE_ONLY:-false}" == "true" ]]; then
      echo "ERROR: Choose either Small-only or Core-only continuation, not both."
      exit 1
    fi
    if [[ "${ORI_FINE_TUNE_SMALL_ONLY:-false}" == "true" ]]; then
      FINE_TUNE_EXTRA_ARGS+=(--skip-core)
      echo "Small-only continuation requested; Ori Core weights will remain untouched."
    fi
    if [[ "${ORI_FINE_TUNE_CORE_ONLY:-false}" == "true" ]]; then
      FINE_TUNE_EXTRA_ARGS+=(--skip-small)
      echo "Core-only continuation requested; Ori Small weights will remain untouched."
    fi

    SMALL_TRAINING_DATA="${CANDIDATE_ROOT}/ori-small-training.jsonl"
    # Prompt filtering keeps the first canonical prompt, so put the most
    # specialized and recently curated answers first. This preserves the
    # dedicated greeting examples and latest curated responses on collisions.
    cat tensorflow_core/data/ori_small_greeting_training.jsonl > "${SMALL_TRAINING_DATA}"
    cat tensorflow_core/data/ori_small_curated_v4.jsonl >> "${SMALL_TRAINING_DATA}"
    cat tensorflow_core/data/ori_small_curated_v3.jsonl >> "${SMALL_TRAINING_DATA}"
    cat tensorflow_core/data/ori_small_curated_v2.jsonl >> "${SMALL_TRAINING_DATA}"
    cat tensorflow_core/data/ori_small_incremental.jsonl >> "${SMALL_TRAINING_DATA}"
    echo "Including hand-curated supervised examples and dedicated greeting examples in Ori Small training."

    python tensorflow_core/fine_tune_existing.py \
      --core-input "${CORE_MODEL}" \
      --core-output "${CANDIDATE_ROOT}/models/ori_core.keras" \
      --small-input-dir "${LM_DIR}" \
      --small-output-dir "${CANDIDATE_ROOT}/artifacts/ori-small" \
      --core-data tensorflow_core/data/ori_core_incremental.jsonl \
      --core-eval-data tensorflow_core/data/ori_core_eval_incremental.jsonl \
      --small-data "${SMALL_TRAINING_DATA}" \
      --small-replay-data tensorflow_core/data/ori_training_expanded.jsonl \
      --small-eval-data tensorflow_core/data/ori_eval_expanded.jsonl \
      --core-epochs "${ORI_CORE_FINE_TUNE_EPOCHS:-1}" \
      --small-epochs "${ORI_SMALL_FINE_TUNE_EPOCHS:-4}" \
      --small-english-epochs "${ORI_SMALL_ENGLISH_FINE_TUNE_EPOCHS:-3}" \
      --small-english-max-chars "${ORI_SMALL_ENGLISH_MAX_CHARS:-500000}" \
      --batch-size "${ORI_FINE_TUNE_BATCH_SIZE:-2}" \
      --small-learning-rate "${ORI_SMALL_FINE_TUNE_LEARNING_RATE:-5e-6}" \
      --summary "${CANDIDATE_ROOT}/fine-tune-summary.json" \
      "${FINE_TUNE_EXTRA_ARGS[@]}"

    SMALL_ACCEPTED="$(SUMMARY_PATH="${CANDIDATE_ROOT}/fine-tune-summary.json" python - <<'PY'
import json
import os
from pathlib import Path

report = json.loads(Path(os.environ["SUMMARY_PATH"]).read_text(encoding="utf-8"))
small = report.get("small")
print("true" if isinstance(small, dict) and small.get("accepted") is True else "false")
PY
)"

    echo "Installing accepted candidates and preserving all skipped model checkpoints..."
    if [[ -f "${CANDIDATE_ROOT}/models/ori_core.keras" ]]; then
      cp "${CANDIDATE_ROOT}/models/ori_core.keras" "${CORE_MODEL}"
    else
      echo "Ori Core was intentionally left unchanged."
    fi
    if [[ "${ORI_FINE_TUNE_CORE_ONLY:-false}" != "true" ]]; then
      if [[ "${SMALL_ACCEPTED}" == "true" ]]; then
        if [[ ! -f "${CANDIDATE_ROOT}/artifacts/ori-small/config.json" \
              || ! -f "${CANDIDATE_ROOT}/artifacts/ori-small/ori_tokenizer.model" \
              || ! -f "${CANDIDATE_ROOT}/artifacts/ori-small/model.weights.h5" ]]; then
          echo "ERROR: Accepted Ori Small candidate is missing required artifacts."
          exit 1
        fi
        rm -rf "${LM_DIR}"
        cp -a "${CANDIDATE_ROOT}/artifacts/ori-small" "${LM_DIR}"
        echo "Ori Small candidate passed all quality gates and was promoted."
      else
        echo "Ori Small candidate failed quality gates; preserving the existing checkpoint unchanged."
      fi
    else
      echo "Ori Small was intentionally left unchanged."
    fi
    cache_base_models

    mkdir -p "$(dirname "${FINE_TUNE_MARKER}")"
    printf '%s\n' "${ORI_FINE_TUNE_REVISION}" > "${FINE_TUNE_MARKER}.tmp"
    mv "${FINE_TUNE_MARKER}.tmp" "${FINE_TUNE_MARKER}"
    echo "Fine-tune revision ${ORI_FINE_TUNE_REVISION} completed and recorded."
  fi
fi

# Specialist bootstrap is a one-time, explicitly authorized operation.
# Its revision marker prevents later code-only deployments from retraining workers.
if [[ "${ORI_TRAIN_SPECIALISTS:-false}" == "true" ]]; then
  if [[ "${ORI_ALLOW_SPECIALIST_BOOTSTRAP:-false}" != "true" ]]; then
    echo "ERROR: Specialist bootstrap is blocked."
    echo "It requires both ORI_TRAIN_SPECIALISTS=true and ORI_ALLOW_SPECIALIST_BOOTSTRAP=true."
    exit 1
  fi

  SPECIALIST_REVISION="${ORI_SPECIALIST_BOOTSTRAP_REVISION:-}"
  if [[ ! "${SPECIALIST_REVISION}" =~ ^[A-Za-z0-9._-]{1,64}$ ]]; then
    echo "ERROR: ORI_SPECIALIST_BOOTSTRAP_REVISION must be 1-64 letters, numbers, dots, underscores, or hyphens."
    exit 1
  fi

  SPECIALIST_MARKER="${CACHE_DIR}/specialist-bootstrap/${SPECIALIST_REVISION}.done"
  SPECIALIST_FAILURE_MARKER="${SPECIALIST_MARKER}.failed"
  if [[ -f "${SPECIALIST_FAILURE_MARKER}" ]]; then
    echo "Specialist bootstrap revision ${SPECIALIST_REVISION} previously failed its quality gate; skipping retry."
    echo "Use a new ORI_SPECIALIST_BOOTSTRAP_REVISION after changing training data or settings."
  elif [[ -f "${SPECIALIST_MARKER}" ]]; then
    selected="${ORI_SPECIALIST_WORKER:-coder}"
    case "$selected" in
      coder)
        worker_artifacts_complete "ori-coder" || { echo "ERROR: Cached Ori Coder artifacts are incomplete."; exit 1; }
        ;;
      3d)
        worker_artifacts_complete "ori-3d" || { echo "ERROR: Cached Ori 3D artifacts are incomplete."; exit 1; }
        ;;
      all)
        worker_artifacts_complete "ori-coder" || { echo "ERROR: Cached Ori Coder artifacts are incomplete."; exit 1; }
        if worker_artifacts_complete "ori-3d"; then
          echo "Cached Ori 3D artifacts are available."
        else
          echo "Ori 3D remains unavailable; the last optional bootstrap did not pass its quality gate."
        fi
        ;;
      *)
        echo "ERROR: Unsupported ORI_SPECIALIST_WORKER: $selected"
        exit 1
        ;;
    esac
    echo "Specialist bootstrap revision ${SPECIALIST_REVISION} was already processed; skipping training."
  else
    echo "Explicitly authorized one-time specialist bootstrap..."
    if python tensorflow_core/train_specialists.py --base-model-dir "${LM_DIR}" --output-root artifacts --worker "${ORI_SPECIALIST_WORKER:-coder}" --code-epochs "${ORI_CODER_EPOCHS:-10}" --cad-epochs "${ORI_3D_EPOCHS:-10}"; then
      cache_specialist_models

      mkdir -p "$(dirname "${SPECIALIST_MARKER}")"
      printf '%s\n' "${SPECIALIST_REVISION}" > "${SPECIALIST_MARKER}.tmp"
      mv "${SPECIALIST_MARKER}.tmp" "${SPECIALIST_MARKER}"
      echo "Specialist bootstrap revision ${SPECIALIST_REVISION} completed and recorded."
    else
      if [[ "${ORI_SPECIALIST_WORKER:-coder}" == "3d" ]]; then
        echo "WARNING: Ori 3D did not pass its geometry quality gate."
        echo "No new 3D weights were cached; the worker remains unavailable."
        echo "Leaving any previously cached Ori 3D checkpoint untouched after rejection."
        mkdir -p "$(dirname "${SPECIALIST_FAILURE_MARKER}")"
        printf '%s\n' "${SPECIALIST_REVISION}" > "${SPECIALIST_FAILURE_MARKER}"
      elif [[ "${ORI_SPECIALIST_WORKER:-coder}" == "all" ]]; then
        echo "WARNING: Optional Ori 3D training did not pass its geometry quality gate."
        echo "Retaining Ori Coder and leaving Ori 3D unavailable."
        echo "Preserving any previously cached Ori 3D checkpoint after the optional candidate fails."
        cache_specialist_models
        mkdir -p "$(dirname "${SPECIALIST_MARKER}")"
        printf '%s\n' "${SPECIALIST_REVISION}" > "${SPECIALIST_MARKER}.tmp"
        mv "${SPECIALIST_MARKER}.tmp" "${SPECIALIST_MARKER}"
      else
        echo "ERROR: Required specialist training failed."
        exit 1
      fi
    fi
  fi
else
  echo "Specialist bootstrap is disabled; restoring only previously cached workers."
fi


# The image model is a local, fixed pretrained ImageNet classifier. It is
# prepared once and restored from Render's persistent build cache; this does
# not rebuild Ori Core or Ori Small and never downloads weights at inference.
vision_artifacts_complete() {
  [[ -s "${CACHE_DIR}/artifacts/ori-vision/mobilenet_v3_small.weights.h5" \
      && -s "${CACHE_DIR}/artifacts/ori-vision/imagenet_class_index.json" \
      && -s "${CACHE_DIR}/artifacts/ori-vision/efficientdet-lite0/saved_model.pb" ]]
}
local_vision_artifacts_complete() {
  [[ -s "artifacts/ori-vision/mobilenet_v3_small.weights.h5" \
      && -s "artifacts/ori-vision/imagenet_class_index.json" \
      && -s "artifacts/ori-vision/efficientdet-lite0/saved_model.pb" ]]
}

if [[ "${ORI_PREPARE_VISION:-true}" == "true" ]]; then
  VISION_REVISION="${ORI_VISION_BOOTSTRAP_REVISION:-ori-vision-imagenet-v1}"
  if [[ ! "${VISION_REVISION}" =~ ^[A-Za-z0-9._-]{1,64}$ ]]; then
    echo "ERROR: ORI_VISION_BOOTSTRAP_REVISION must be 1-64 safe characters."
    exit 1
  fi

  VISION_MARKER="${CACHE_DIR}/vision-bootstrap/${VISION_REVISION}.done"
  if vision_artifacts_complete; then
    echo "Restoring cached Ori classification and object-detection artifacts."
    rm -rf artifacts/ori-vision
    cp -a "${CACHE_DIR}/artifacts/ori-vision" artifacts/ori-vision
  else
    echo "Preparing MobileNetV3Small and EfficientDet-Lite0 vision artifacts..."
    rm -rf artifacts/ori-vision
    python tensorflow_core/prepare_vision.py --output-dir artifacts/ori-vision
    local_vision_artifacts_complete || { echo "ERROR: Ori vision artifacts are incomplete."; exit 1; }
    mkdir -p "${CACHE_DIR}/artifacts"
    rm -rf "${CACHE_DIR}/artifacts/ori-vision"
    cp -a artifacts/ori-vision "${CACHE_DIR}/artifacts/ori-vision"
  fi
  mkdir -p "$(dirname "${VISION_MARKER}")"
  printf '%s\n' "${VISION_REVISION}" > "${VISION_MARKER}.tmp"
  mv "${VISION_MARKER}.tmp" "${VISION_MARKER}"
else
  echo "Ori vision bootstrap is disabled; using cached artifacts if available."
fi

echo "Ori Intelligence model preparation completed."
