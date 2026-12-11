#!/usr/bin/env bash
# Stands in for UNIVTAC_PYTHON so that SimpleTouch's eval_simpletac.sh starts its
# evaluator driver through collect/driver.py (same interpreter, same arguments).
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
exec "${OPSD_SIM_PYTHON:-python}" "$here/driver.py" "$@"
