"""Copy the canonical shared C engine (common/nanoml) into every Arduino sketch.

Arduino only compiles files inside the sketch folder, so each sketch keeps a
copy under src/nanoml. Run this after editing common/nanoml:
    python tools/sync_engine.py
"""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "common" / "nanoml"
SKETCH_SRC_DIRS = [
    ROOT / "B1_teach_a_gesture" / "firmware" / "b1_gesture" / "src" / "nanoml",
    ROOT / "B2_learned_compression" / "firmware" / "b2_encoder" / "src" / "nanoml",
]


def sync() -> None:
    for dst in SKETCH_SRC_DIRS:
        if not dst.parent.parent.exists():
            continue
        dst.mkdir(parents=True, exist_ok=True)
        changed = 0
        for f in SRC.glob("*.[ch]"):
            t = dst / f.name
            if not t.exists() or t.read_bytes() != f.read_bytes():   # copy only real changes
                shutil.copy2(f, t)
                changed += 1
        if changed:
            print(f"synced {changed} file(s) {SRC.relative_to(ROOT)} -> {dst.relative_to(ROOT)}")


if __name__ == "__main__":
    sync()
