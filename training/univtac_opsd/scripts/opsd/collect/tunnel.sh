#!/usr/bin/env bash
# Keep a reverse SSH tunnel open from the machine that serves the policy to the
# simulation machine: <sim host>:PORT -> this machine's PORT. Run it here, next to the
# policy server, in its own tmux. It reconnects whenever the connection drops; the
# recorder on the other side waits and repeats its request (collect/recorder.py).
#
# Both ends are the IPv4 loopback address: the policy server listens on IPv4 only, and
# 'localhost' may resolve to ::1 first. The tunnel uses a connection of its own (no
# shared control master) and never prompts: without key authentication it fails where
# it can be seen instead of waiting at a password prompt.
set -u
: "${OPSD_SIM_HOST:?Set the ssh host (alias) of the simulation machine}"
port=${PORT:-8000}
while true; do
  ssh -N -o BatchMode=yes -o ConnectTimeout=15 -o ControlMaster=no -o ControlPath=none \
    -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -o ExitOnForwardFailure=yes \
    -R "127.0.0.1:$port:127.0.0.1:$port" "$OPSD_SIM_HOST"
  echo "$(date '+%F %T') tunnel closed (ssh exit $?); reconnecting in 5 s" >&2
  sleep 5
done
