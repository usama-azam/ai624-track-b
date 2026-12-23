// B1 firmware configuration. Everything that changes an experiment is either
// here (compile time) or settable over serial (CFG / SEG / AXIS commands).
#pragma once

// ---- learning budget -------------------------------------------------------
// Set B1_ENABLE_LEARNER 0 and flash once to measure the SRAM that inference,
// the core and the drivers leave free (command MEM -> "free_now").
// Put (free_now - safety margin) here and keep it FIXED for all comparisons.
#ifndef B1_ENABLE_LEARNER
#define B1_ENABLE_LEARNER 1
#endif
#ifndef B1_LEARN_BUDGET
#define B1_LEARN_BUDGET 175104u   // measured free_now 191488 B (learner off) - 16 KB margin
#endif

// ---- default learner configuration (overridable with CFG) -----------------
#define B1_DEF_SPLIT 3        // 0 raw, 1..4 after conv i, 5 after GAP (head only)
#define B1_DEF_BITS 4         // replay storage bits: 32, 8, 4, 2
#define B1_DEF_POLICY 2       // 0 none, 1 uniform, 2 class-balanced
#define B1_DEF_EVICT 1        // 0 random, 1 herding
#define B1_DEF_STEPS 60
#define B1_DEF_LR 0.0003f
#define B1_N_TEACH 5          // examples per taught gesture

// ---- IMU / segmentation -----------------------------------------------------
#define SERIAL_BAUD 115200
#define SEG_MAX_LEN 300       // samples (~3.0 s at the measured ~99 Hz IMU rate)
#define SEG_PREROLL 8         // samples kept from before the start (~80 ms)
#define SEG_ON_THR 1.2f       // motion energy to start (rad/s + 2*|acc|-1g)
#define SEG_OFF_THR 0.6f      // energy below this ...
// Segmentation times are in milliseconds and measured with micros(), so they do not depend on the IMU rate
// (2026-12-05: the LSM9DS1 delivers ~99 Hz, not the nominal 119 Hz, so the old sample counts were off by 20 %).
#define SEG_ON_MS 25          // energy above SEG_ON_THR this long to start
#define SEG_OFF_MS 250        // energy below SEG_OFF_THR this long to end (pokes, V and X turn around without stopping)
#define SEG_REFRACT_MS 500    // ignore new starts this long after a gesture ends (arm settling / returning)
#define SEG_MIN_MS 200        // shorter segments are rejected (bumps, taps)
#define SEG_TEACH_GAP_MS 2000 // after each teaching example, ignore all movement this long AND until the board has
                              // been still for 300 ms (time to return to the start position; prints TEACHREADY)
#define SEG_TEACH_MIN_MS 400  // teaching examples shorter than this are not kept (the 2026-12-05 demo kept two
                              // 0.2 s bumps from picking the board up; real gestures there lasted 0.77-1.84 s)
#define ACC_CLAMP_G 3.1f      // Wii Remote accelerometer saturates around 3 g

// Axis map from the Nano's LSM9DS1 frame to the 6DMG convention
//   out[i] = sign[i] * in[perm[i]],  acc: 0..2 -> x,y,z ; gyro: 0..2 -> yaw,pitch,roll
// Measured 2026-11-21 with python/calibrate_axes_static.py (4 held poses, results/b1_axis_map_static.json):
//   board +z = up, -y = front, +x = right; gyro turns 74/99/81 deg on the predicted axes.
// Run time override:  AXIS ax ay az gx gy gz   (signed 1-based indices)
// 2026-12-17: changed from { 1, 3, 2 } / { 3, 1, -2 } (the 2026-11-21 pose calibration) to the hold actually used
// in the labelled recordings: kit flat, chips up, USB plug toward the wrist, the Nano's antenna end pointing at the
// screen (photo of the hold from that session). In board axes: +x forward, +y right, +z up. The 11-21 calibration
// must have been done with the kit a quarter turn from this.
// Evidence: 42 labelled recordings scored under all 24 orientations, this one is the clear best
// (wide_norm_qat 22/42 against 4/42 with the old map; the 2026-12-05 attempts 19/36 against 8/36):
// results/b1_nano_holds_rafay_20261217.md, b1_nano_holds_match20261205.md (python nano_dataset.py holds).
// For the old hold send:  AXIS 1 3 2 3 1 -2
#define AXIS_ACC_DEFAULT  { 2, 3, -1 }
#define AXIS_GYRO_DEFAULT { 3, 2, 1 }
// LSM9DS1 gyro zero-rate offset (deg/s, board frame), measured still in the same run; subtracted before mapping.
// Run time override:  GBIAS gx gy gz
#define GYRO_BIAS_DPS { 9.78f, 12.78f, 2.61f }
