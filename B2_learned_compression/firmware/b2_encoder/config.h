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

#define B2_BLE_NAME "AI624-B2"
#define B2_SERIAL_BAUD 115200
#define B2_CAM_FPS 5           // OV7675 setting: 1, 5, 10, 15, 30
#define B2_DEFAULT_MTU 23      // until the host reports the negotiated ATT MTU (MTU <n>)
#define B2_MAX_NOTIFY 244
#define B2_BLE_GAP_US 30000       // min us between BLE notifications (from the GAP sweep; runtime: GAP <us>)

#define B2_SVC_UUID  "e2a10000-6a2f-4c55-9a59-0b2c0de00000"
#define B2_DATA_UUID "e2a10001-6a2f-4c55-9a59-0b2c0de00000"
#define B2_CTRL_UUID "e2a10002-6a2f-4c55-9a59-0b2c0de00000"
