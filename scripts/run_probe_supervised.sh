#!/bin/bash
# Re-launch scripts/run_probe.py with --resume until the run's manifest.json exists (survives crashes and node restarts of the
# worker pool; per-state files are atomic).  Usage: scripts/run_probe_supervised.sh configs/probes/<cfg>.yaml [workers]
cd "$(dirname "$0")/.." || exit 1
CFG=$1; W=${2:-6}
NAME=$(/home/rishabh/.conda/envs/reframe/bin/python -c "import yaml,sys;print(yaml.safe_load(open('$CFG'))['name'])")
ROOT=/ICONAS/users/rishabh/reframe/data/probes/$NAME
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [ ! -d "$ROOT" ]; then
  /home/rishabh/.conda/envs/reframe/bin/python scripts/run_probe.py run --config "$CFG" --workers "$W"
fi
until [ -f "$ROOT/manifest.json" ]; do
  /home/rishabh/.conda/envs/reframe/bin/python scripts/run_probe.py run --config "$CFG" --workers "$W" --resume
  [ -f "$ROOT/manifest.json" ] || sleep 30
done
