#!/usr/bin/env bash
# Collect everything the paper needs from $REFRAME_RUNS into results/, then run the analysis.
set -euo pipefail
cd "$(dirname "$0")/.."
python scripts/collect_results.py main --name main > "$REFRAME_RUNS/collect_main.log"
[ -d "$REFRAME_RUNS/online" ] && python scripts/collect_results.py online --name online > "$REFRAME_RUNS/collect_online.log"
[ -d "$REFRAME_RUNS/confirm" ] && python scripts/collect_results.py confirm --name confirm > "$REFRAME_RUNS/collect_confirm.log"
python scripts/pack_scores.py
python scripts/pack_extra.py
python scripts/analyze_grasps.py --methods frozen everywhere reach grasp transport place
[ -f results/cost.json ] || python scripts/measure_cost.py
python scripts/analyze.py | tee results/summary.txt
