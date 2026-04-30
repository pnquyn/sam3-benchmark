#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/common.sh"

activate_venv
ensure_dir "${RF100_ROOT}"
ensure_var ROBOFLOW_API_KEY

RF100_VARIANT="${1:-full}"
export ROBOFLOW_API_KEY

case "${RF100_VARIANT}" in
  full)
    python - <<'PY'
from rf100vl import download_rf100vl
import os
download_rf100vl(path=os.environ["RF100_ROOT"], model_format="coco", overwrite=False)
PY
    ;;
  fsod)
    python - <<'PY'
from rf100vl import download_rf100vl_fsod
import os
download_rf100vl_fsod(path=os.environ["RF100_ROOT"], model_format="coco", overwrite=False)
PY
    ;;
  *)
    echo "Usage: $0 [full|fsod]" >&2
    exit 1
    ;;
esac
