#!/usr/bin/env bash
# Create a portable Python virtual environment for azul-llm (works on any machine).
#
# Usage:
#   bash scripts/setup_venv.sh
#
# Optional environment variables:
#   PYTHON           Python executable to create the venv with (default: python3)
#   VENV_DIR         Target virtual environment directory (default: <repo>/.venv)
#   TORCH_INDEX_URL  Custom PyTorch wheel index URL, e.g. https://download.pytorch.org/whl/cu124
#   USE_UV           Set to 0 to force stdlib venv + pip even if uv is installed (default: 1)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
VENV_DIR="${VENV_DIR:-$ROOT/.venv}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-}"
USE_UV="${USE_UV:-1}"

if [ "$USE_UV" != "0" ] && command -v uv >/dev/null 2>&1; then
  [ -d "$VENV_DIR" ] || uv venv --python "$PYTHON" "$VENV_DIR"
  PIP_INSTALL=(uv pip install --python "$VENV_DIR/bin/python")
else
  [ -d "$VENV_DIR" ] || "$PYTHON" -m venv "$VENV_DIR"
  "$VENV_DIR/bin/python" -m pip install --upgrade pip
  PIP_INSTALL=("$VENV_DIR/bin/python" -m pip install)
fi

if ! "$VENV_DIR/bin/python" -c "import torch" >/dev/null 2>&1; then
  if [ -n "$TORCH_INDEX_URL" ]; then
    "${PIP_INSTALL[@]}" --index-url "$TORCH_INDEX_URL" torch
  else
    "${PIP_INSTALL[@]}" torch
  fi
fi

"${PIP_INSTALL[@]}" \
  "transformers>=5.15" \
  "flash-linear-attention>=0.4.2" \
  safetensors tokenizers huggingface_hub einops accelerate tqdm \
  "numpy>=1.24" matplotlib setuptools packaging pyyaml

"${PIP_INSTALL[@]}" -e "$ROOT/packages/azul-env" --no-deps

"$VENV_DIR/bin/python" - <<'PY'
import azul_env, torch, transformers
print("torch:", torch.__version__, "cuda:", torch.version.cuda, "available:", torch.cuda.is_available())
print("transformers:", transformers.__version__)
try:
    import fla
    print("fla:", fla.__version__)
except ImportError:
    print("fla: not installed (eager fallback)")
print("azul_env:", azul_env.__file__)
PY

echo "SETUP_DONE ($VENV_DIR)"
