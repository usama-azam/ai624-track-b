# shared by the step scripts: go to the repo, activate the Python environment, log everything
STEPS_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO="$(dirname "$STEPS_DIR")"
LOG="$STEPS_DIR/logs/$(basename "$0" .command)_$(date +%Y%m%d_%H%M%S).log"
mkdir -p "$STEPS_DIR/logs"
cd "$REPO" || exit 1
if [ -f "$REPO/.venv/bin/activate" ]; then source "$REPO/.venv/bin/activate"; fi
export PYTHONUNBUFFERED=1
run() {   # run <folder> <command...>  : prints and logs, remembers a failure
  local dir="$1"; shift
  echo "" | tee -a "$LOG"; echo ">>> ($dir) $*" | tee -a "$LOG"
  ( cd "$REPO/$dir" && "$@" ) 2>&1 | tee -a "$LOG"
  local rc=${PIPESTATUS[0]}
  if [ "$rc" != "0" ]; then FAILED=1; echo "!!! exit code $rc" | tee -a "$LOG"; fi
}
finish() {
  echo "" | tee -a "$LOG"
  if [ -n "$FAILED" ]; then echo "STEP FAILED  (log: $LOG)" | tee -a "$LOG"; else echo "STEP OK  (log: $LOG)" | tee -a "$LOG"; fi
  echo; read -r -p "Press Enter to close this window. " _
}
B1=B1_teach_a_gesture/python
B2=B2_learned_compression/python
