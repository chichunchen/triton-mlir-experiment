#!/usr/bin/env bash

set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
VENV_DIR="$ROOT/.venv"
TRITON_SRC=""
TRITON_HOME_DIR="$ROOT"
MAX_JOBS="${MAX_JOBS:-8}"
TORCH_INDEX_URL="https://download.pytorch.org/whl/cu126"
SKIP_TORCH=0
PIN_VENDOR_TRITON=1

usage() {
  cat <<'EOF'
Usage: ./setup.sh [options]

Options:
  --triton-src PATH   Use an existing Triton source checkout instead of cloning one.
  --triton-home PATH  Triton cache/toolchain root. Default: this repo.
  --venv-dir PATH     Virtualenv location. Default: ./.venv
  --max-jobs N        MAX_JOBS passed to Triton's editable install. Default: 8
  --skip-torch        Skip installing torch.
  -h, --help          Show this help text.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --triton-src)
      TRITON_SRC="$2"
      PIN_VENDOR_TRITON=0
      shift 2
      ;;
    --venv-dir)
      VENV_DIR="$2"
      shift 2
      ;;
    --triton-home)
      TRITON_HOME_DIR="$2"
      shift 2
      ;;
    --max-jobs)
      MAX_JOBS="$2"
      shift 2
      ;;
    --skip-torch)
      SKIP_TORCH=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

source "$ROOT/triton.version"

if [[ -z "$TRITON_SRC" ]]; then
  TRITON_SRC="$ROOT/.vendor/triton"
fi

mkdir -p "$(dirname "$TRITON_SRC")"

if [[ ! -e "$TRITON_SRC" ]]; then
  git clone "$TRITON_REPOSITORY" "$TRITON_SRC"
fi

if [[ "$PIN_VENDOR_TRITON" -eq 1 && -d "$TRITON_SRC/.git" ]]; then
  git -C "$TRITON_SRC" fetch --depth 1 origin "$TRITON_REF"
  git -C "$TRITON_SRC" checkout "$TRITON_REF"
fi

if [[ ! -f "$TRITON_SRC/python/requirements.txt" ]]; then
  echo "expected Triton checkout at $TRITON_SRC" >&2
  exit 1
fi

python3 -m venv "$VENV_DIR"
"$VENV_DIR/bin/pip" install -r "$TRITON_SRC/python/requirements.txt"
TRITON_HOME="$TRITON_HOME_DIR" MAX_JOBS="$MAX_JOBS" "$VENV_DIR/bin/pip" install --no-build-isolation -e "$TRITON_SRC"
"$VENV_DIR/bin/pip" install -e "$ROOT"

if [[ "$SKIP_TORCH" -eq 0 ]]; then
  "$VENV_DIR/bin/pip" install torch --index-url "$TORCH_INDEX_URL"
fi

TRITON_SRC_ABS=$(cd "$TRITON_SRC" && pwd)
TRITON_HOME_ABS=$(cd "$TRITON_HOME_DIR" && pwd)
VENV_DIR_ABS=$(cd "$(dirname "$VENV_DIR")" && pwd)/$(basename "$VENV_DIR")

cat > "$ROOT/.triton-experiments.env" <<EOF
TRITON_SOURCE_DIR="$TRITON_SRC_ABS"
VENV_DIR="$VENV_DIR_ABS"
TRITON_HOME="$TRITON_HOME_ABS"
EOF

printf 'setup complete\n'
printf '  Triton source: %s\n' "$TRITON_SRC_ABS"
printf '  venv:          %s\n' "$VENV_DIR_ABS"
printf '  next:          ./run.sh --refresh-artifacts\n'
