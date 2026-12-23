#!/bin/bash
# Practice ONE gesture: resets the board, teaches twist_cw (5 examples), tests it 5 times, then 2x twist_ccw. About 3 minutes.
source "$(dirname "$0")/_common.sh"
run $B1 python teach_one.py --gesture twist_cw --tests 5 --also twist_ccw
finish
