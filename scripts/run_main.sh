#!/usr/bin/env bash
# The registered main experiments. Finished steps are skipped, so the script can be restarted at any time.
#   bash scripts/run_main.sh            needs REFRAME_CKPT_ROOT, REFRAME_RUNS and PYTHONPATH (environment/setup.sh)
set -euo pipefail
cd "$(dirname "$0")/.."
CAN=can_dppo_e5000; CAN8=can_dppo_e8000; SQUARE=square_dsrl_td100_e3000
WORKERS=${WORKERS:-4}
mkdir -p "$REFRAME_RUNS/jobs"

collect() {  # policy, source set: rollouts and interfaces
  [ -f "$REFRAME_RUNS/base/$1_source_r$2_1200.pkl" ] || python scripts/collect_base.py --ckpt "$1" --split source --episodes 1200 --run-seed "$2" --extra 8 --workers "$WORKERS"
  [ -f "$REFRAME_RUNS/itf/$1/source_r$2_1200/report_k8.json" ] || python scripts/make_interfaces.py --ckpt "$1" --source "source_r$2_1200" --seed "$2"
}
score() {    # policy:objective pairs, for all source sets
  for co in "$@"; do for s in 11 12 13 14 15; do
    [ -f "$REFRAME_RUNS/scores/${co%%:*}_${co##*:}_source_r${s}_1200.json" ] || echo "${co%%:*} ${co##*:} source_r${s}_1200"
  done; done | OMP_NUM_THREADS=1 xargs -r -P "$WORKERS" -L 1 sh -c 'python scripts/phase_scores.py --ckpt "$0" --objective "$1" --source "$2"'
}
stage() {    # stage, replicate
  python scripts/make_jobs.py "$1" --replicates "$2" > "$REFRAME_RUNS/jobs/$1_r$2.json"
  python scripts/run_jobs.py "$REFRAME_RUNS/jobs/$1_r$2.json" --workers "$WORKERS"
}

for r in 1 2 3 4 5; do
  collect $CAN $((10 + r)); collect $SQUARE $((10 + r))
  stage single $r
done
score $SQUARE:success $SQUARE:fast $CAN:success $CAN:fast $CAN:precise
for st in baselines ablations data online; do
  for r in 1 2 3 4 5; do stage $st $r; done
done
for r in 1 2 3 4 5; do
  collect $CAN8 $((10 + r))
  stage second_policy $r
done
score $CAN8:precise
for r in 1 2 3 4 5; do stage budget $r; done                              # exploratory, see "Deviations and additions" in RESEARCH_PLAN.md
python scripts/eval_mixed.py --workers "$WORKERS"
python scripts/eval_mixed.py --workers "$WORKERS" --names composed_quarter selected_quarter
python scripts/eval_mixed.py --workers "$WORKERS" --names {zero,half,box}_noise{,_selected} {quarter,most}_noise {selected,everywhere}_{mean,scale} half_noise_{reach,grasp,transport,place}
FOLLOWUP=$(python scripts/make_jobs.py followup)
# shellcheck disable=SC2086
python scripts/eval_robust.py --workers "$WORKERS" --sd 0.01 0.02 --episodes 100 --runs $FOLLOWUP
python scripts/trace_episodes.py --workers "$WORKERS" --episodes 100 --runs $FOLLOWUP "main/$SQUARE/success/"{grasp,everywhere_x4}/r{1..5} "main/$CAN/success/everywhere_x4/r"{1..5} \
  "mixed/$SQUARE/success/half_noise_selected/r"{1..5} "mixed/$CAN/success/half_noise_selected/r"{1..5}
