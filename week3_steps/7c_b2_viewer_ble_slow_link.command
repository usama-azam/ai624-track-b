#!/bin/bash
# Same Bluetooth demo with a longer pause between packets (45 ms instead of 30 ms): slower, but fewer lost packets.
# Use this if key R ("decoder grid") says "dropped incomplete BLE frame" with the normal Bluetooth viewer.
source "$(dirname "$0")/_common.sh"
run $B2 python b2_viewer.py --link ble --decab-dir ../runs/stage2/b2_out --gap-us 45000
finish
