#!/bin/bash
# The B1 demo for the presentation (about 8 minutes): still test, the 14 original gestures once, teach the two twists
# on the board, test them, the originals again (forgetting), twist mirror test. Board must carry the B1 firmware.
source "$(dirname "$0")/_common.sh"
run $B1 python live_demo.py --reps 1 --all-base
finish
