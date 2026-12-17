#!/bin/bash
# One time: Python environment with everything the board tools need (5-10 minutes, needs internet).
source "$(dirname "$0")/_common.sh"
PY=""
for c in python3.13 python3.12 python3.11 python3.10 python3; do
  if command -v $c >/dev/null 2>&1 && $c -c 'import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)'; then PY=$c; break; fi
done
if [ -z "$PY" ]; then
  echo "No Python 3.10 or newer found. Install Python 3.12 from https://www.python.org/downloads/ and run this again." | tee -a "$LOG"
  FAILED=1; finish; exit 1
fi
echo "using $($PY --version)" | tee -a "$LOG"
[ -d "$REPO/.venv" ] || run . $PY -m venv .venv
source "$REPO/.venv/bin/activate"
run . python -m pip install --upgrade pip
run . python -m pip install -r requirements.txt
run $B1 python -c "import torch, serial, bleak, pygame, numpy; import b1sim; b1sim.build(); print('python packages and host build OK')"
finish
