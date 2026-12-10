#!/usr/bin/env bash
# Reproduce Table IV: 2x2 inference ablation of the same model checkpoint
# (without/with --legal_list x raw/constrained decoding) against teacher on seeds 10500:10510.
#
# Usage:
#   bash scripts/reproduce_table4.sh [MODEL_DIR] [OUT_DIR]
#
# Example:
#   bash scripts/reproduce_table4.sh models/Qwen3.5-0.8B-Azul eval_out/table4
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL="${1:-$ROOT/models/Qwen3.5-0.8B-Azul}"
OUT_DIR="${2:-$ROOT/eval_out/table4}"
SEEDS="${SEEDS:-10500:10510}"
OPPONENT="${OPPONENT:-teacher}"
WORKERS="${WORKERS:-8}"
MAX_BATCH="${MAX_BATCH:-64}"

if [ -n "${PYTHON:-}" ]; then
  PY="$PYTHON"
elif [ -x "$ROOT/.venv/bin/python" ]; then
  PY="$ROOT/.venv/bin/python"
else
  PY="python3"
fi

if [ ! -e "$MODEL" ]; then
  echo "Model not found at: $MODEL" >&2
  echo "Download it first, e.g.:" >&2
  echo "  pip install modelscope" >&2
  echo "  modelscope download --model Lyan233/Qwen3.5-0.8B-Azul --local_dir models/Qwen3.5-0.8B-Azul" >&2
  exit 1
fi

cd "$ROOT"
export PYTHONPATH="${ROOT}${PYTHONPATH:+:$PYTHONPATH}"

echo "[1/3] Evaluating without --legal_list (raw, constrained)..."
"$PY" -m evaluation.eval_llm \
  --model "$MODEL" \
  --name rl6b \
  --modes raw,constrained \
  --prefix none \
  --opponents "$OPPONENT" \
  --seeds "$SEEDS" \
  --temperature 0 \
  --workers "$WORKERS" \
  --max_batch "$MAX_BATCH" \
  --out "$OUT_DIR/no_list"

echo "[2/3] Evaluating with --legal_list (raw, constrained)..."
"$PY" -m evaluation.eval_llm \
  --model "$MODEL" \
  --name rl6b \
  --modes raw,constrained \
  --prefix none \
  --opponents "$OPPONENT" \
  --seeds "$SEEDS" \
  --temperature 0 \
  --workers "$WORKERS" \
  --max_batch "$MAX_BATCH" \
  --legal_list \
  --out "$OUT_DIR/legal_list"

echo "[3/3] Generating Table IV from two-seat game records..."
"$PY" -m evaluation.table4 \
  --no_list "$OUT_DIR/no_list" \
  --legal_list "$OUT_DIR/legal_list" \
  --opponent "$OPPONENT" \
  --out "$OUT_DIR/table4.md"
