#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Tancho V4 Isaac Lab / Isaac Sim environment bootstrap.
# Verified with V4 training: Isaac Sim 5.1.0, Isaac Lab main @ b4c3210247 (isaaclab 0.54.4),
# Python 3.11, Torch 2.7.0 cu128, rsl-rl-lib 5.0.1.
# Override defaults with: ENV_NAME=env_isaaclab INSTALL_ROOT=$HOME ./setup_tancho_v4_isaac_lab_env.sh

ENV_NAME="${ENV_NAME:-env_isaaclab}"
INSTALL_ROOT="${INSTALL_ROOT:-$HOME}"
ISAACLAB_DIR="${ISAACLAB_DIR:-$INSTALL_ROOT/IsaacLab}"
ISAACLAB_REF="${ISAACLAB_REF:-${ISAACLAB_TAG:-b4c3210247}}"

if ! command -v conda >/dev/null 2>&1; then
  echo "conda was not found. Install Miniconda/Anaconda first, then rerun this script." >&2
  exit 1
fi

if ! command -v git >/dev/null 2>&1; then
  echo "git was not found. Install git first, then rerun this script." >&2
  exit 1
fi

# Isaac Lab's installer calls `tabs`, which fails on a "dumb" terminal (e.g. when run by an agent).
if [ -z "${TERM:-}" ] || [ "$TERM" = "dumb" ]; then export TERM=xterm-256color; fi

CONDA_BASE="$(conda info --base)"
source "$CONDA_BASE/etc/profile.d/conda.sh"

if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  conda create -n "$ENV_NAME" python=3.11 -y
fi
conda activate "$ENV_NAME"

python -m pip install --upgrade pip setuptools wheel
python -m pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com

if [ ! -d "$ISAACLAB_DIR/.git" ]; then
  mkdir -p "$(dirname "$ISAACLAB_DIR")"
  git clone https://github.com/isaac-sim/IsaacLab.git "$ISAACLAB_DIR"
fi

cd "$ISAACLAB_DIR"
git fetch origin --tags
git checkout "$ISAACLAB_REF"
./isaaclab.sh --install
python -m pip install "rsl-rl-lib==5.0.1"
python -m pip install -r "$SCRIPT_DIR/../../requirements.txt"
# Last, so nothing above can replace it: torch built for CUDA 12.8 (needed by RTX 50-series GPUs).
python -m pip install torch==2.7.0+cu128 torchvision==0.22.0+cu128 \
  --index-url https://download.pytorch.org/whl/cu128

python - <<'PY'
import importlib.metadata as md
import sys
import torch
import rsl_rl

torch.ones(1, device="cuda")  # fails here if this torch build does not support the GPU

print("Tancho V4 Isaac Lab / Isaac Sim environment is ready.")
print("python:", sys.version.split()[0])
print("torch:", torch.__version__)
for name in ("isaacsim", "isaaclab", "isaaclab_rl", "isaaclab_tasks"):
    try:
        print(f"{name}:", md.version(name))
    except Exception as exc:
        print(f"{name}: not found ({exc})")
print("rsl_rl path:", rsl_rl.__file__)
PY

echo ""
echo "Next steps (in Tancho_v4_simready/):"
echo "  conda activate $ENV_NAME"
echo "  pip install -e source/tancho_v4_lab"
echo "  python scripts/list_envs.py"
