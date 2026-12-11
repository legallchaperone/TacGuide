#!/usr/bin/env bash
# Train an OPSD vision-only student on UniVTAC with SimpleTouch's FSDP SFT pipeline.
# Run from anywhere; SIMPLETOUCH_ROOT is the SimpleTouch checkout (default: the
# checkout this directory is copied or symlinked into, as scripts/opsd).
set -euo pipefail

here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
simpletouch_root=${SIMPLETOUCH_ROOT:-$(cd "$here/../.." && pwd)}
if [[ ! -d "$simpletouch_root/rlinf" ]]; then
  echo "Set SIMPLETOUCH_ROOT to a SimpleTouch checkout" >&2
  exit 2
fi
export SIMPLETOUCH_ROOT=$simpletouch_root
cd "$simpletouch_root"
# Parent of this directory provides the scripts.opsd package ('scripts' is a namespace package).
opsd_root=$(cd "$here/../.." && pwd)

task=${OPSD_TASK:-insert_hole}
case "$task" in
  lift_bottle|put_bottle_in_shelf|pull_out_key|insert_hole|grasp_classify|insert_HDMI) camera_type=head ;;
  lift_can|insert_tube) camera_type=all ;;
  *) echo "Unsupported UniVTAC task: $task" >&2; exit 2 ;;
esac

num_gpus=${SIMPLETOUCH_NUM_GPUS:-8}
if ! [[ "$num_gpus" =~ ^[1-9][0-9]*$ ]] || (( num_gpus > 64 || 64 % num_gpus != 0 )); then
  echo "SIMPLETOUCH_NUM_GPUS must divide the global batch of 64" >&2
  exit 2
fi
micro_batch=${OPSD_MICRO_BATCH:-$((64 / num_gpus))}
export SIMPLETAC_GPU_PLACEMENT=${SIMPLETOUCH_GPU_PLACEMENT:-0-$((num_gpus - 1))}
export EMBODIED_PATH="$simpletouch_root/examples/sft"
export PYTHONPATH="$simpletouch_root:$opsd_root:$simpletouch_root/packages/openpi-client/src${PYTHONPATH:+:$PYTHONPATH}"

: "${SIMPLETOUCH_DATA_ROOT:?Set the UniVTAC dataset root}"
: "${SIMPLETOUCH_NORM_STATS_PATH:?Set the task normalization stats (norm_stats.json of the teacher)}"
: "${SIMPLETOUCH_T3_PATH:?Set the T3-large encoder directory}"
: "${SIMPLETOUCH_TOKENIZER_PATH:?Set the PaliGemma tokenizer path}"
: "${TACITTOUCH_TEACHER_CHECKPOINT:?Set the completed SimpleTouch teacher checkpoint directory}"
: "${OPSD_STUDENT_INIT:?Run init_from_teacher.py and set its output directory}"
# Not read by OPSD (the student starts from OPSD_STUDENT_INIT) but required by the base config.
export SIMPLETOUCH_BASE_MODEL_PATH=${SIMPLETOUCH_BASE_MODEL_PATH:-$OPSD_STUDENT_INIT}

exec "${SIMPLETOUCH_PYTHON:-python}" "$here/train.py" \
  "hydra.searchpath=[file://$EMBODIED_PATH/config,file://$here/config]" \
  '+tacittouch=univtac' '+opsd=univtac' \
  "data.task=$task" "data.camera_type=$camera_type" \
  "actor.micro_batch_size=$micro_batch" "$@"
