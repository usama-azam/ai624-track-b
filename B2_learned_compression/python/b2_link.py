"""Host side of the B2 link: USB serial or BLE (bleak), same message format.

Messages put on `link.q`:
    ("text", str)                      device '#' lines (serial only)
    ("frame", hdr: dict, payload: bytes, t_first, t_last)   latent frame (type 1)
    ("raw", hdr, rgb565_bytes, t_first, t_last)             raw camera frame (type 2)
"""
from __future__ import annotations

import asyncio
import atexit
import queue
import struct
import threading
import time

import serial
import serial.tools.list_ports

SVC = "e2a10000-6a2f-4c55-9a59-0b2c0de00000"
DATA = "e2a10001-6a2f-4c55-9a59-0b2c0de00000"
CTRL = "e2a10002-6a2f-4c55-9a59-0b2c0de00000"
NAME = "AI624-B2"


def parse_header(b: bytes) -> dict:
    magic, fid, N, bits, k, typ, H, W, cap, enc = struct.unpack("<2sHBBBBHHII", b[:20])
    # byte 7: frame type in the low nibble, encoder id (ENC 0|1) in the high nibble (2026-12-14)
    return dict(fid=fid, N=N, bits=bits, k=k, type=typ & 0x0F, model=typ >> 4, H=H, W=W, cap_us=cap, enc_us=enc)


def find_serial() -> str:
    for p in serial.tools.list_ports.comports():
        if p.vid in (0x2341, 0x2A03):
            return p.device
    raise RuntimeError("no Arduino serial port")


class SerialLink:
    kind = "serial"
    connected = True

    def __init__(self, port=None):
        self.ser = serial.Serial(port or find_serial(), 115200, timeout=0.05)
        self.q: queue.Queue = queue.Queue()
        self.stop = threading.Event()
        self.rx_bytes = 0
        threading.Thread(target=self._run, daemon=True).start()

    def send(self, cmd: str):
        self.ser.write((cmd + "\n").encode())

    def _emit(self, typ, body, t0, t1):
        hdr = parse_header(body[:20]) if len(body) >= 20 else {}
        if typ == 1:
            self.q.put(("frame", hdr, body[20:], t0, t1))
        elif typ == 2:
            self.q.put(("raw", hdr, body[20:], t0, t1))
        elif typ == 3:
            self.q.put(("tput", len(body), t1))

    def _run(self):
        buf = bytearray(); t_first = None
        while not self.stop.is_set():
            data = self.ser.read(4096)
            if data:
                if t_first is None:
                    t_first = time.time()
                buf += data; self.rx_bytes += len(data)
            while buf:
                if buf[0] == 0xA5:
                    if len(buf) < 6:
                        break
                    if buf[1] != 0x5A:
                        buf.pop(0); continue
                    L = struct.unpack("<I", bytes(buf[2:6]))[0]
                    if L > 200000:
                        buf.pop(0); continue
                    if len(buf) < 6 + L + 1:
                        break
                    body = bytes(buf[6:6 + L]); chk = buf[6 + L]
                    del buf[:7 + L]
                    if (sum(body) & 0xFF) != chk:
                        self.q.put(("text", "#HOST checksum error")); continue
                    self._emit(body[0], body[1:], t_first or time.time(), time.time())
                    t_first = None
                else:
                    nl = buf.find(b"\n")
                    if nl < 0:
                        if len(buf) > 4096:
                            buf.clear()
                        break
                    line = bytes(buf[:nl]).decode(errors="replace").strip()
                    del buf[:nl + 1]
                    if line:
                        self.q.put(("text", line))
                    t_first = None

    def close(self):
        self.stop.set(); time.sleep(0.1); self.ser.close()


class BleLink:
    """BLE link to the board.

    Robustness (2026-12-13, after the link got stuck three times on a new PC):
    - commands wait up to CMD_TIMEOUT_S for the board's ATT response. The board answers a write only between
      frames, so one sent during capture + encode waits ~3.5-4.5 s; the old 5 s limit was too tight, and the
      resulting TimeoutError ended scripts without a clean disconnect;
    - a heartbeat ("HB", write without response) every HB_PERIOD_S feeds the board's host-silence watchdog
      (B2_BLE_HOST_TIMEOUT_MS): if this process dies without disconnecting and Windows keeps the link open, the
      board drops it by itself (after 8 s + its longest busy stretch: ~8 s idle, ~12 s while streaming) instead
      of staying 'connected' to nobody;
    - writes are serialised (one GATT write at a time), and close() also runs at interpreter exit.
    """
    kind = "ble"
    CMD_TIMEOUT_S = 15.0
    HB_PERIOD_S = 3.0

    def __init__(self, name=NAME, timeout=15.0):
        self.q: queue.Queue = queue.Queue()
        self.loop = asyncio.new_event_loop()
        self.client = None
        self.mtu = 23
        self.rx_bytes = 0
        self._buf = bytearray(); self._t0 = None
        self.name, self.timeout = name, timeout
        self.connected = False; self.reconnects = 0
        self._wlock = threading.Lock()
        self._closed = threading.Event()
        ready = threading.Event()
        self._err = None
        threading.Thread(target=self._thread, args=(name, timeout, ready), daemon=True).start()
        ready.wait(3 * timeout + 15)
        if self._err:
            raise RuntimeError(self._err)
        atexit.register(self.close)
        threading.Thread(target=self._heartbeat, daemon=True).start()
        self.send(f"MTU {self.mtu}")

    def _write(self, data: bytes, response: bool, timeout: float):
        fut = asyncio.run_coroutine_threadsafe(self.client.write_gatt_char(CTRL, data, response=response), self.loop)
        try:
            return fut.result(timeout)
        except BaseException:
            fut.cancel()
            raise

    def _heartbeat(self):
        while not self._closed.wait(self.HB_PERIOD_S):
            # skip while a command is in flight: the command itself proves to the board that the host is alive
            if not self.connected or not self._wlock.acquire(blocking=False):
                continue
            try:
                self._write(b"HB", response=False, timeout=5.0)
            except Exception:  # noqa: BLE001 - a lost heartbeat is harmless; link loss is reported by bleak
                pass
            finally:
                self._wlock.release()

    def _thread(self, name, timeout, ready):
        asyncio.set_event_loop(self.loop)
        try:
            self.loop.run_until_complete(self._connect(name, timeout))
        except Exception as e:  # noqa
            self._err = f"BLE connect failed: {e}"
        ready.set()
        if not self._err:
            self.loop.run_forever()

    async def _connect(self, name, timeout):
        from bleak import BleakClient, BleakScanner
        dev = None
        for _ in range(3):   # right after a disconnect Windows may take a while to report the board again
            dev = await BleakScanner.find_device_by_name(name, timeout=timeout)
            if dev is not None:
                break
        if dev is None:
            raise RuntimeError(f"device '{name}' not found")
        self.client = BleakClient(dev, disconnected_callback=self._on_disconnect)
        await self.client.connect()
        self.connected = True
        self.mtu = getattr(self.client, "mtu_size", 23) or 23
        await self.client.start_notify(DATA, self._on_notify)

    def _on_disconnect(self, _client):
        if self.connected:
            self.q.put(("text", "#HOST BLE link lost"))
        self.connected = False

    def reconnect(self) -> bool:
        """blocking re-scan + reconnect (the board re-advertises after a disconnect)"""
        try:
            fut = asyncio.run_coroutine_threadsafe(self._connect(self.name, self.timeout), self.loop)
            fut.result(3 * self.timeout + 20)
            self.reconnects += 1
            self.send(f"MTU {self.mtu}")
            self.q.put(("text", f"#HOST BLE reconnected (#{self.reconnects})"))
            return True
        except Exception as e:  # noqa
            self.connected = False
            self.q.put(("text", f"#HOST reconnect failed: {str(e)[:40]}"))
            return False

    def _on_notify(self, _h, data: bytearray):
        self.rx_bytes += len(data)
        if len(data) < 2:
            return
        flags = data[1]
        if flags >> 4 == 3:          # throughput-test filler (TPUT)
            self.q.put(("tput", len(data), time.time())); return
        if flags & 1:
            self._buf = bytearray(); self._t0 = time.time(); self._seq = 0; self._ok = True
        if data[0] != (getattr(self, "_seq", 0) & 0xFF):   # a notification went missing -> frame unusable
            self._ok = False
        self._seq = data[0] + 1
        self._buf += data[2:]
        if flags & 2:
            body = bytes(self._buf); typ = flags >> 4
            if not getattr(self, "_ok", False) or len(body) < 20:
                self.bad_frames = getattr(self, "bad_frames", 0) + 1
                self.q.put(("text", "#HOST dropped incomplete BLE frame"))
            else:
                hdr = parse_header(body[:20])
                self.q.put(("frame" if typ == 1 else "raw", hdr, body[20:], self._t0, time.time()))
            self._t0 = None; self._ok = False

    def send(self, cmd: str):
        with self._wlock:
            self._write(cmd.encode(), response=True, timeout=self.CMD_TIMEOUT_S)

    def close(self):
        if self._closed.is_set():
            return
        self._closed.set()
        try:
            with self._wlock:   # let an in-flight command finish, so the disconnect is not refused as busy
                asyncio.run_coroutine_threadsafe(self.client.disconnect(), self.loop).result(10)
        except Exception:
            pass
        self.connected = False
        self.loop.call_soon_threadsafe(self.loop.stop)
