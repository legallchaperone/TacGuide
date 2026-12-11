#!/usr/bin/env bash
# One on-policy OPSD round: OPSD on a round built by aggregate.py (demonstrations +
# recorded student rollouts), starting from an earlier OPSD checkpoint
# (init_from_student.py). Same environment variables as train_univtac.sh, except that
# the data root and the statistics file come from the round. Extra Hydra overrides go
# at the end (to continue an interrupted round: runner.resume_dir=.../global_step_N).
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
: "${OPSD_ROUND_ROOT:?Set the round directory written by 'aggregate.py build'}"
: "${OPSD_ROUND_NAME:?Name this round, e.g. r1 (it is part of the output directory)}"
: "${OPSD_STUDENT_INIT:?Run init_from_student.py and set its output directory}"
: "${SIMPLETOUCH_OUTPUT_ROOT:?Set the output root (absolute path)}"
if [[ "$SIMPLETOUCH_OUTPUT_ROOT" != /* || ! "$OPSD_ROUND_NAME" =~ ^[A-Za-z0-9_.-]+$ ]]; then
  echo "SIMPLETOUCH_OUTPUT_ROOT must be absolute and OPSD_ROUND_NAME one plain word" >&2
  exit 2
fi

num_gpus=${SIMPLETOUCH_NUM_GPUS:-8}
export OPSD_MICRO_BATCH=${OPSD_MICRO_BATCH:-$((64 / num_gpus))}
passes=${OPSD_PASSES:-3}
if ! [[ "$passes" =~ ^[1-9][0-9]*$ ]]; then
  echo "OPSD_PASSES must be a positive integer" >&2
  exit 2
fi

# Checks the round (links, sizes, mtimes, statistics) and prints task, data_root,
# norm_stats, episode_end, frames and steps_per_pass as shell assignments.
assignments=$("${SIMPLETOUCH_PYTHON:-python}" "$here/aggregate.py" plan \
  --round "$OPSD_ROUND_ROOT" --micro-batch "$OPSD_MICRO_BATCH" --gpus "$num_gpus")
eval "$assignments"

max_steps=$((steps_per_pass * passes))
checkpoints="$SIMPLETOUCH_OUTPUT_ROOT/opsd_onpolicy_${task}_${OPSD_ROUND_NAME}/checkpoints"
resuming=0
for argument in "$@"; do
  [[ "$argument" == runner.resume_dir=* ]] && resuming=1
done
if (( ! resuming )) && [[ -e "$checkpoints" ]]; then
  echo "$checkpoints exists. Choose another OPSD_ROUND_NAME, or continue it with runner.resume_dir=..." >&2
  exit 2
fi

export OPSD_ROUND_NAME OPSD_TASK=$task
export SIMPLETOUCH_DATA_ROOT=$data_root SIMPLETOUCH_NORM_STATS_PATH=$norm_stats
echo "On-policy round $OPSD_ROUND_NAME ($task): $frames frames, $steps_per_pass steps per pass," \
  "$passes passes = $max_steps steps, checkpoint every $steps_per_pass steps," \
  "micro-batch $OPSD_MICRO_BATCH on $num_gpus GPU(s) -> $checkpoints"

exec bash "$here/train_univtac.sh" '+opsd_round=onpolicy' \
  "data.episode_end=$episode_end" \
  "runner.max_steps=$max_steps" "runner.save_interval=$steps_per_pass" \
  "actor.optim.total_training_steps=$max_steps" "$@"
