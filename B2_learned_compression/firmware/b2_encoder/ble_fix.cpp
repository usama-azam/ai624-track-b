/*
 * Workaround for an ArduinoBLE 2.1.0 hang (kept inside the sketch, the installed library is untouched).
 *
 * HCIClass::sendAclPkt() spins in `while (_pendingPkt >= _maxPkt) poll();` with no timeout, and a
 * disconnect never resets _pendingPkt. If the link drops while a notification waits for a controller
 * buffer, the loop never exits and the sketch freezes (we hit this twice during BLE throughput tests).
 * Both members are private, so this one translation unit opens the class to read/reset them:
 *   ble_fix_pending() / ble_fix_max() let ble_notify() wait for a free buffer itself (with a timeout),
 *   ble_fix_reset() is called from the BLEDisconnected handler.
 */
#include "config.h"
#if B2_USE_BLE
#include <Arduino.h>
#include <ArduinoBLE.h>
#define private public
#include <utility/HCI.h>
#undef private

extern "C" int ble_fix_pending(void) { return HCI._pendingPkt; }
extern "C" int ble_fix_max(void) { return HCI._maxPkt; }
extern "C" void ble_fix_reset(void) { HCI._pendingPkt = 0; }
#endif

#if B2_USE_BLE
// controller still holding a link-layer connection that ArduinoBLE already forgot -> advertising is refused.
// Ask the controller to drop every plausible connection handle (errors for unknown handles are harmless).
extern "C" void ble_fix_drop_all(void) {
  for (uint16_t h = 0; h < 0x10; h++) HCI.disconnect(h);
}
#endif
