#!/bin/bash
# B1 demo for a timed slot (about 5 minutes): 5 original gestures once, teach the two twists on the board (5 examples
# each), test each twice, the 5 originals again, twist mirror test. START IT BEFORE YOUR SLOT: the board reset at the
# start takes 21 s; then it waits for Enter.
source "$(dirname "$0")/_common.sh"
run $B1 python live_demo.py --quick
finish
