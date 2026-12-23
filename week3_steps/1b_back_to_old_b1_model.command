#!/bin/bash
# Only if the new model fails live: back to the week-2 model (wide_qat). Afterwards upload b1_gesture.ino again.
source "$(dirname "$0")/_common.sh"
run $B1 python use_model.py wide_qat
echo "NEXT: Arduino IDE -> Upload b1_gesture.ino again." | tee -a "$LOG"
finish
