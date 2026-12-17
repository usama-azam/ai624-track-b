"""Serial link to the B1 firmware (USB CDC)."""
from __future__ import annotations

import json
import time

import serial
import serial.tools.list_ports

ARDUINO_VIDS = {0x2341, 0x2A03}


def find_port() -> str:
    ports = list(serial.tools.list_ports.comports())
    for p in ports:
        if p.vid in ARDUINO_VIDS:
            return p.device
    raise RuntimeError("No Arduino found. Ports: " + ", ".join(f"{p.device} ({p.description})" for p in ports))


class Board:
    def __init__(self, port: str | None = None, baud: int = 115200, verbose: bool = False):
        self.port = port or find_port()
        self.ser = serial.Serial(self.port, baud, timeout=0.1)
        self.verbose = verbose
        time.sleep(0.5)
        self.ser.reset_input_buffer()

    def close(self):
        self.ser.close()

    def send(self, line: str):
        if self.verbose:
            print(">>", line[:120])
        data = (line + "\n").encode()
        # small chunks: the Mbed USB-CDC receive buffer can overrun on long lines
        # (2026-12-17, macOS: 64-byte chunks every 2 ms lost characters of the 780-byte X/TEACHX lines;
        #  32 bytes every 4 ms, and flush after each chunk so the OS does not merge them again)
        for i in range(0, len(data), 32):
            self.ser.write(data[i:i + 32])
            if len(data) > 32:
                self.ser.flush()
                time.sleep(0.004)

    def readline(self, timeout: float = 5.0) -> str | None:
        end = time.time() + timeout
        buf = b""
        while time.time() < end:
            c = self.ser.readline()
            if c:
                buf += c
                if buf.endswith(b"\n"):
                    s = buf.decode(errors="replace").strip()
                    if self.verbose:
                        print("<<", s[:160])
                    return s
        return None

    def wait_for(self, prefixes, timeout: float = 10.0, collect: list | None = None) -> str:
        if isinstance(prefixes, str):
            prefixes = (prefixes,)
        end = time.time() + timeout
        while time.time() < end:
            s = self.readline(max(0.05, end - time.time()))
            if s is None:
                continue
            if collect is not None:
                collect.append(s)
            if s.startswith(tuple(prefixes)):
                return s
            if s.startswith("ERR"):
                raise RuntimeError(s)
        raise TimeoutError(f"no {prefixes} within {timeout}s")

    def cmd(self, line: str, expect, timeout: float = 10.0) -> str:
        self.send(line)
        return self.wait_for(expect, timeout)

    @staticmethod
    def json_of(line: str) -> dict:
        return json.loads(line[line.index("{"):])

    # convenience ------------------------------------------------------------
    def info(self) -> dict:
        return self.json_of(self.cmd("INFO", "INFO"))

    def mem(self) -> tuple[dict, dict]:
        self.send("MEM")
        m = self.json_of(self.wait_for("MEM"))
        p = self.json_of(self.wait_for("PLAN"))
        return m, p

    def configure(self, **kw) -> dict:
        args = " ".join(f"{k}={v}" for k, v in kw.items())
        self.send(f"CFG {args}")
        self.wait_for("CFGDONE", 60)
        return self.json_of(self.wait_for("PLAN", 10))

    def _resync(self):
        """after a mangled long line: end whatever partial line the board still holds, drop its answer"""
        time.sleep(0.05)
        self.ser.write(b"\n"); self.ser.flush()
        time.sleep(0.1)
        self.ser.reset_input_buffer()
        self.retries = getattr(self, "retries", 0) + 1

    @staticmethod
    def _mangled(e: Exception) -> bool:
        return "ERR hex" in str(e) or "ERR unknown" in str(e)

    def predict(self, x, baseline: bool = False) -> tuple[int, float, list[float]]:
        h = bytes((int(v) & 0xFF) for v in x).hex()
        for attempt in range(5):
            try:
                s = self.cmd(("XB " if baseline else "X ") + h, "P ", 10)
                break
            except RuntimeError as e:
                if not self._mangled(e) or attempt == 4:
                    raise
                self._resync()
        parts = s.split()
        return int(parts[1]), float(parts[2].split("=")[1]), [float(v) for v in parts[3:]]

    def teach_injected(self, cls: int, X) -> dict:
        for x in X:
            line = f"TEACHX {cls} " + bytes((int(v) & 0xFF) for v in x).hex()
            for attempt in range(5):
                try:
                    self.cmd(line, "ADDED", 10); break
                except RuntimeError as e:
                    if not self._mangled(e) or attempt == 4:
                        raise
                    self._resync()
        s = self.cmd(f"TRAIN {cls}", "TRAINED", 600)
        return dict(kv.split("=", 1) for kv in s.split()[1:] if "=" in kv)
