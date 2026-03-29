#!/usr/bin/env bash

set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
if [[ -f "$ROOT/.triton-experiments.env" ]]; then
  # shellcheck disable=SC1091
  source "$ROOT/.triton-experiments.env"
fi

VENV_DIR="${VENV_DIR:-$ROOT/.venv}"
PYTHON="$VENV_DIR/bin/python"

if [[ ! -x "$PYTHON" ]]; then
  echo "missing virtualenv at $VENV_DIR; run ./setup.sh first" >&2
  exit 1
fi

export TRITON_HOME="${TRITON_HOME:-$ROOT}"

cd "$ROOT"
exec "$PYTHON" -m triton_mlir_experiments.run_all "$@"
