#!/bin/bash
# Puts the week-3 model (wide_norm_qat) into the B1 firmware source. Afterwards: upload b1_gesture.ino in Arduino IDE.
source "$(dirname "$0")/_common.sh"
run $B1 python use_model.py wide_norm_qat
echo "NEXT: Arduino IDE -> open B1_teach_a_gesture/firmware/b1_gesture/b1_gesture.ino -> Upload. Then close the Serial Monitor." | tee -a "$LOG"
finish
