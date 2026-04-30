#!/usr/bin/env bash
set -euo pipefail

SERVER_SCRIPTS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_PROJECT_ROOT="$(cd "${SERVER_SCRIPTS_DIR}/../.." && pwd)"

SAM3_ENV_FILE="${SAM3_ENV_FILE:-${SERVER_SCRIPTS_DIR}/sam3_server.env}"
if [[ -f "${SAM3_ENV_FILE}" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "${SAM3_ENV_FILE}"
  set +a
fi

PROJECT_ROOT="${PROJECT_ROOT:-${DEFAULT_PROJECT_ROOT}}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
VENV_DIR="${VENV_DIR:-${PROJECT_ROOT}/.venv-sam3}"
DATA_ROOT="${DATA_ROOT:-${PROJECT_ROOT}/data}"
OUT_ROOT="${OUT_ROOT:-${PROJECT_ROOT}/outputs}"
CACHE_ROOT="${CACHE_ROOT:-${PROJECT_ROOT}/.cache}"
HF_HOME="${HF_HOME:-${CACHE_ROOT}/huggingface}"
HF_MODEL_REPO="${HF_MODEL_REPO:-facebook/sam3}"
ODINW_ROOT="${ODINW_ROOT:-${DATA_ROOT}/odinw13}"
RF100_ROOT="${RF100_ROOT:-${DATA_ROOT}/rf100-vl}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-${PROJECT_ROOT}/checkpoints/sam3.pt}"
PYTORCH_INDEX_URL="${PYTORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
NUM_GPUS="${NUM_GPUS:-1}"
NUM_WORKERS="${NUM_WORKERS:-4}"
TRAIN_WORKERS="${TRAIN_WORKERS:-4}"
VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-1}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-1}"
SAM3_RESOLUTION="${SAM3_RESOLUTION:-1008}"
GATHER_PRED_VIA_FILESYS="${GATHER_PRED_VIA_FILESYS:-false}"

BPE_PATH="${BPE_PATH:-${PROJECT_ROOT}/sam3/assets/bpe_simple_vocab_16e6.txt.gz}"

ensure_dir() {
  mkdir -p "$1"
}

ensure_var() {
  local var_name="$1"
  if [[ -z "${!var_name:-}" ]]; then
    echo "Missing required variable: ${var_name}" >&2
    exit 1
  fi
}

activate_venv() {
  if [[ ! -f "${VENV_DIR}/bin/activate" ]]; then
    echo "Virtualenv not found at ${VENV_DIR}. Run setup_sam3_env.sh first." >&2
    exit 1
  fi
  # shellcheck disable=SC1091
  source "${VENV_DIR}/bin/activate"
}

run_from_project_root() {
  cd "${PROJECT_ROOT}"
}
