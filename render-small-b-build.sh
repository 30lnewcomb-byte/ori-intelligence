#!/usr/bin/env bash
set -euo pipefail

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

echo "Ori Small B build preparation completed."
