#!/usr/bin/env bash
# Build ~/code/azul-llm/.venv on ps without re-downloading torch:
# hard-link torch/triton/CUDA wheels already installed in ~/code/ll_isaac/.venv (same FS, same Python 3.10),
# then install the small remaining packages with uv.
set -euo pipefail
ROOT=~/code/azul-llm
SRC=~/code/ll_isaac/.venv/lib/python3.10/site-packages
UV=~/code/Legged_leashing/.venv-boot/bin/uv
export UV_CACHE_DIR=~/data/azul-llm/.uv-cache
mkdir -p ~/data/azul-llm "$UV_CACHE_DIR"

df -h / | tail -1
if [ -d ~/.cache/pip ]; then echo "clearing pip cache (approved by user)"; rm -rf ~/.cache/pip; fi
df -h / | tail -1

[ -d $ROOT/.venv ] || $UV venv --python /usr/bin/python3.10 $ROOT/.venv
DST=$ROOT/.venv/lib/python3.10/site-packages
cd "$SRC"
for p in torch torch-2.14.1.dist-info torchgen functorch triton triton-3.8.0.dist-info nvidia cuda \
         cuda_bindings-13.4.4.dist-info cuda_pathfinder-1.8.3.dist-info cuda_toolkit-13.0.3.0.dist-info \
         nvidia_*.dist-info numpy numpy-1.26.4.dist-info numpy.libs \
         sympy sympy-1.14.0.dist-info mpmath mpmath-1.3.0.dist-info networkx networkx-3.4.2.dist-info \
         jinja2 jinja2-3.1.6.dist-info markupsafe markupsafe-3.0.4.dist-info filelock filelock-4.1.0.dist-info \
         fsspec fsspec-2026.9.0.dist-info typing_extensions.py typing_extensions-4.16.0.dist-info; do
  [ -e "$DST/$p" ] || cp -al "$p" "$DST/"
done
echo "hard-linked torch stack"
"$ROOT/.venv/bin/python" -c "import torch; print('torch', torch.__version__, torch.cuda.is_available())"

VIRTUAL_ENV=$ROOT/.venv $UV pip install --python $ROOT/.venv/bin/python \
  "transformers>=5.15" "flash-linear-attention>=0.4.2" safetensors tokenizers huggingface_hub einops \
  accelerate tqdm setuptools packaging pyyaml
VIRTUAL_ENV=$ROOT/.venv $UV pip install --python $ROOT/.venv/bin/python -e $ROOT/packages/azul-env --no-deps
"$ROOT/.venv/bin/python" - <<'PY'
import torch, transformers, fla
print("torch", torch.__version__, "cuda", torch.version.cuda, torch.cuda.is_available())
print("transformers", transformers.__version__, "fla", fla.__version__)
PY
df -h / | tail -1
echo SETUP_DONE
