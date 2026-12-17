#!/bin/bash
# YOU perform gestures: labelled live run, teaches all six new gestures on the board (about 15 minutes).
source "$(dirname "$0")/_common.sh"
run $B1 python live_demo.py --teach all --all-base
finish
