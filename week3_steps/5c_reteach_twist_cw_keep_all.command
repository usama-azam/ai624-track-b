#!/bin/bash
# Re-teach twist_cw WITHOUT resetting the board: everything it learned since power-on is kept (do not unplug before).
# Then tests twist_cw 5 times and twist_ccw, swipe_right, swipe_left twice each. About 4 minutes.
source "$(dirname "$0")/_common.sh"
run $B1 python teach_one.py --gesture twist_cw --keep --tests 5 --also twist_ccw swipe_right swipe_left
finish
