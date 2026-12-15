// B2 firmware configuration
#pragma once

// 1 = row-streamed encoder (line buffers), 0 = naive whole-feature-map encoder.
// The naive build is the "memory wall" experiment: it allocates the RGB888 input
// and every intermediate map statically, so the linker reports how far it overflows.
#ifndef B2_STREAMING
#define B2_STREAMING 1
#endif

// 1 = include the ArduinoBLE transport (otherwise USB serial only)
#ifndef B2_USE_BLE
#define B2_USE_BLE 1
#endif

// Hardware watchdog (nRF WDT): reset the board if the firmware hangs or crashes for this long. 0 = off.
#define B2_HW_WATCHDOG_MS 30000
#define B2_BLE_NAME "AI624-B2"
#define B2_SERIAL_BAUD 115200
#define B2_CAM_FPS 5           // OV7675 setting: Harvard_TinyMLx accepts only 1 or 5 on the Nano 33 (CPU reads the pixels)
#define B2_DEFAULT_MTU 23      // until the host reports the negotiated ATT MTU (MTU <n>)
#define B2_MAX_NOTIFY 244
#define B2_BLE_GAP_US 30000       // min us between BLE notifications (from the GAP sweep; runtime: GAP <us>)
// Host-silence watchdog: the host (b2_link.BleLink) writes HB every 3 s. If a connected host sends nothing for longer
// than this base PLUS the longest stretch the board itself did not poll BLE (capture + encode: ~4 s fast kernel,
// ~10 s KERNEL ref; measured at run time), the board drops the link and advertises again. Covers a host process
// that crashed or was killed while Windows keeps its BLE link open (2026-12-13).
// Base = 2 heartbeat periods (one heartbeat may be lost) + 2 s margin. 0 = off. Runtime: HBTIMEOUT <ms>
#define B2_BLE_HOST_TIMEOUT_MS 8000
// While no host is connected, restart advertising this often; after this many refusals in a row, reset the board.
#define B2_ADV_REFRESH_MS 10000
#define B2_ADV_MAX_FAILS 3
// 1 = reset the board after the watchdog drops a silent host (the radio was unusable afterwards every time)
#define B2_RESET_AFTER_SILENT_DROP 1
// idle time (BLE polled) between the last notification and the next camera capture; runtime: GUARD <ms>
#define B2_CAP_GUARD_MS 0

// ---- frame-rate work (2026-12-14) ----
// Largest prefix sent while streaming (default K and cap for BUDGET/BW). Channels 13-16 add nothing in the
// deployed models (Kodak PSNR k=12 == k=16), so sending them only costs link time. SNAP/BOTH still send all N.
// Runtime: KMAX <k>
#define B2_K_MAX 12
// 1 = over BLE, send frame i while frame i+1 is being encoded (the encoder calls back after every row); the
// next capture only starts after the previous frame is fully sent (readFrame() turns interrupts off).
// Runtime: OVERLAP 0|1
#define B2_TX_OVERLAP 1
// encoder at boot: 0 = main codec (encoder_model.h, s222), 1 = fast encoder (encoder_model_fast.h, p8). Runtime: ENC 0|1
#define B2_DEFAULT_MODEL 0

#define B2_SVC_UUID  "e2a10000-6a2f-4c55-9a59-0b2c0de00000"
#define B2_DATA_UUID "e2a10001-6a2f-4c55-9a59-0b2c0de00000"
#define B2_CTRL_UUID "e2a10002-6a2f-4c55-9a59-0b2c0de00000"
