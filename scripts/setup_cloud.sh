#!/usr/bin/env bash
# CPU-only setup on Ubuntu 24.04 with Python 3.11 and uv (Claude Code cloud container).  About two minutes.
#   bash scripts/setup_cloud.sh [venv directory]      default: ../reframe_work/venv
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
VENV="${1:-$REPO/../reframe_work/venv}"
if ! ldconfig -p | grep -q libOSMesa; then
  apt-get update -qq && apt-get install -y -qq --no-install-recommends libosmesa6 libegl1 libgl1
fi
[ -x "$VENV/bin/python" ] || uv venv --python 3.11 "$VENV"
export VIRTUAL_ENV="$VENV" UV_LINK_MODE=copy
uv pip install -r "$REPO/environment/requirements.cloud.txt"
# robosuite and robomimic pin old mujoco bindings in their metadata, so these two go in without dependency resolution
uv pip install --no-deps robosuite==1.4.1 mujoco==3.1.6
uv pip install --no-deps -e "$REPO"
MUJOCO_GL=osmesa "$VENV/bin/python" -c "import torch, mujoco, robosuite; print('torch', torch.__version__, 'mujoco', mujoco.__version__, 'robosuite', robosuite.__version__)"
