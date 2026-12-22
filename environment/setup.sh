#!/bin/bash
# Set up a CPU-only Ubuntu machine for the redesigned project (Python 3.11, no GPU needed).
#   bash environment/setup.sh <workspace directory>
# It creates <workspace>/venv, downloads the released checkpoints to <workspace>/ckpt and writes <workspace>/env.sh.
# Network: PyPI, drive.google.com, drive.usercontent.google.com.
set -euo pipefail
WS=$(realpath -m "${1:?workspace directory}"); REPO=$(cd "$(dirname "$0")/.." && pwd)
SUDO=$([ "$(id -u)" = 0 ] || echo sudo)
$SUDO apt-get update -qq
$SUDO apt-get install -y -qq g++ libegl1 libgl1-mesa-dri libosmesa6 ffmpeg poppler-utils \
    latexmk texlive-latex-extra texlive-publishers texlive-science texlive-fonts-recommended texlive-bibtex-extra cm-super
mkdir -p "$WS/ckpt" "$WS/runs"
python3.11 -m venv "$WS/venv"
"$WS/venv/bin/python" -m pip install -q --no-deps -r "$REPO/environment/requirements.redesign.lock.txt"
cat > "$WS/env.sh" <<EOF
. $WS/venv/bin/activate
export PYTHONPATH=$REPO OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl REFRAME_CKPT_ROOT=$WS/ckpt REFRAME_RUNS=$WS/runs
cd $REPO
EOF
. "$WS/env.sh"
python scripts/fetch_checkpoints.py
echo "Ready. Start every shell with: . $WS/env.sh"
