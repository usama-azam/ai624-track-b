#!/bin/bash
# YOU perform gestures: 14 base gestures x 3 repetitions (about 10 minutes). Big and fast, start and end at rest.
# Open B1_teach_a_gesture/motion_guide/B1_motion_guide_3d.html in a browser first to see each gesture.
source "$(dirname "$0")/_common.sh"
BASE="swipe_right swipe_left swipe_up swipe_down swipe_upright swipe_upleft swipe_downright swipe_downleft poke_right poke_left poke_up poke_down v_shape x_shape"
run $B1 python nano_dataset.py record --person rafay --reps 3 --only $BASE
run $B1 python nano_dataset.py eval --model wide_qat wide_norm_qat --out ../results/b1_nano_eval_$(date +%Y%m%d_%H%M%S).md
finish
