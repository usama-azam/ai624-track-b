#!/bin/bash
# Fallback if Bluetooth is unreliable: the same demo over the USB cable.
source "$(dirname "$0")/_common.sh"
run $B2 python b2_viewer.py --link serial --decab-dir ../runs/stage2/b2_out
finish
