#!/usr/bin/env bash
# Collect rollouts of a served policy in UniVTAC, recording every step (collect/recorder.py).
#
# Run on the simulation machine, in the environment in which SimpleTouch's
# scripts/univtac/eval_simpletac.sh runs (UNIVTAC_DIR, CUROBO_ROOT, GPU_ID, the simulator's
# Python as UNIVTAC_PYTHON or 'python', ...). That script does all the work, unchanged; it
# is only told to start its evaluator driver through collect/sim_python.sh.
#
# The policy server must answer at SERVER_HOST:PORT (default 127.0.0.1:8000), acting
# without touch. Episodes go to $OPSD_COLLECT_DIR/<task>/<seed>.hdf5.
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
: "${SIMPLETOUCH_ROOT:?Set SIMPLETOUCH_ROOT to the SimpleTouch checkout on this machine}"
: "${OPSD_COLLECT_DIR:?Set the directory the episodes are written to (absolute path, local disk)}"
: "${OPSD_COLLECT_TAG:?Name the acting policy, e.g. opsd_insert_hole_gs3000}"
: "${OPSD_EPISODES:?Set the number of scored episodes to collect}"
task=${OPSD_TASK:-insert_hole}
start_seed=${OPSD_START_SEED:-2000000}
if ! [[ "$OPSD_EPISODES" =~ ^[1-9][0-9]*$ && "$start_seed" =~ ^[0-9]+$ ]]; then
  echo "OPSD_EPISODES and OPSD_START_SEED must be integers" >&2
  exit 2
fi
# 1000000-1000099 are the benchmark's evaluation seeds; collecting on them would leak.
if (( start_seed < 2000000 )); then
  echo "OPSD_START_SEED must be at least 2000000 (evaluation uses 1000000-1000099)" >&2
  exit 2
fi
# A seed is recorded once: later runs continue after the newest recorded seed.
newest=""
if [[ -d "$OPSD_COLLECT_DIR/$task" ]]; then
  newest=$(find "$OPSD_COLLECT_DIR/$task" -maxdepth 1 -name '*.hdf5*' -exec basename {} \; \
    | sed -n 's/^\([0-9][0-9]*\)\.hdf5.*$/\1/p' | sort -n | tail -1)
fi
if [[ -n "$newest" ]] && (( start_seed <= newest )); then
  echo "Seeds up to $newest are already recorded in $OPSD_COLLECT_DIR/$task; use OPSD_START_SEED=$((newest + 1))" >&2
  exit 2
fi

export OPSD_COLLECT_DIR OPSD_COLLECT_TAG
export OPSD_SIM_PYTHON=${UNIVTAC_PYTHON:-python}
export UNIVTAC_PYTHON="$here/collect/sim_python.sh"
export UNIVTAC_ENVIRONMENT=${UNIVTAC_ENVIRONMENT:-tacittouch}
# The plain driver: one process, seeds start_seed, start_seed+1, ... until TOTAL_NUM
# episodes are scored. An episode that raised is not counted, so allow some spare seeds,
# but not an endless walk if every episode fails.
export UNIVTAC_EVAL_DRIVER=simpletouch
unset SIMPLETAC_MANAGED_PLAN
export UNIVTAC_START_SEED=$start_seed
export UNIVTAC_MAX_SEED=$((start_seed + 2 * OPSD_EPISODES - 1))
export TOTAL_NUM=$OPSD_EPISODES
export TASK=$task USE_TACTILE=false
export SIMPLETOUCH_EVAL_ROOT=${SIMPLETOUCH_EVAL_ROOT:-$OPSD_COLLECT_DIR/evaluator}

exec bash "$SIMPLETOUCH_ROOT/scripts/univtac/eval_simpletac.sh"
