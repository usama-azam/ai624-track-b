#!/bin/bash
# No gestures needed: recorded visitor data is sent to the board, the board teaches itself (about 15 minutes). Leave it alone.
source "$(dirname "$0")/_common.sh"
run $B1 python device_protocol.py --model wide_norm_qat --visitor C1 --split 3 --bits 4
run $B1 python device_protocol.py --model wide_norm_qat --visitor C1 --split 0 --bits 4
finish
