#!/usr/bin/env bash
# Pull finished episodes from the simulation machine while it collects. Run on the
# machine that initiates ssh (the training machine). Unfinished files (*.partial, *.tmp*)
# and the evaluator's own output are skipped; an interrupted transfer never leaves a
# truncated file under its final name. With OPSD_SYNC_ONCE=1 it makes one pass and exits
# with rsync's status; otherwise it repeats, and a failed pass is retried.
set -u
: "${OPSD_SIM_HOST:?Set the ssh host (alias) of the simulation machine}"
: "${OPSD_REMOTE_DIR:?Set OPSD_COLLECT_DIR as it is on the simulation machine}"
: "${OPSD_LOCAL_DIR:?Set the local directory for the episodes}"
mkdir -p "$OPSD_LOCAL_DIR"
# Never prompts, and a dead connection ends the pass instead of hanging it.
remote_shell='ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30 -o ServerAliveCountMax=3'
while true; do
  status=0
  rsync -a -e "$remote_shell" --partial-dir=.rsync-partial \
    --exclude '*.partial' --exclude '*.tmp*' --exclude 'evaluator/' \
    "$OPSD_SIM_HOST:$OPSD_REMOTE_DIR/" "$OPSD_LOCAL_DIR/" || status=$?
  if [[ "${OPSD_SYNC_ONCE:-0}" == 1 ]]; then
    exit "$status"
  fi
  if (( status )); then
    echo "$(date '+%F %T') rsync failed (exit $status); will retry" >&2
  fi
  sleep "${OPSD_SYNC_INTERVAL:-120}"
done
