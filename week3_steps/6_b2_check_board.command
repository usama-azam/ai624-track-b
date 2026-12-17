#!/bin/bash
# Board must carry the B2 firmware (b2_encoder.ino) with the camera attached. Timing, memory, bit-exact check.
source "$(dirname "$0")/_common.sh"
run $B2 python b2_device_check.py
finish
