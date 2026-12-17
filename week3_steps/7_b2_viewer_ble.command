#!/bin/bash
# B2 live demo over Bluetooth. Turn Bluetooth earbuds off first. Keys: S stream, UP/DOWN budget, P progressive, R decoders, E encoder.
source "$(dirname "$0")/_common.sh"
run $B2 python b2_viewer.py --link ble --decab-dir ../runs/stage2/b2_out
finish
