#!/bin/bash
# Board must carry the B1 firmware with the new model. Memory, timing and host/board agreement (about 2 minutes).
source "$(dirname "$0")/_common.sh"
run $B1 python device_check.py --model wide_norm_qat
finish
