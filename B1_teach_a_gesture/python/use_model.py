"""Put a trained model into the firmware: writes firmware/b1_gesture/src/b1/model_blob.h from models/<name>/model_blob.bin.

    python use_model.py wide_norm_qat     # week 3 model (blob version 2: needs the week-3 b1_learner.c, already in the sketch)
    python use_model.py wide_qat          # back to the week 2 model
Then upload the sketch and run:  python device_check.py --model <name>
"""
import sys
from pathlib import Path

from export_b1 import write_c_header

HERE = Path(__file__).resolve().parent
name = sys.argv[1] if len(sys.argv) > 1 else sys.exit(__doc__)
blob = (HERE.parent / "models" / name / "model_blob.bin").read_bytes()
hdr = HERE.parent / "firmware" / "b1_gesture" / "src" / "b1" / "model_blob.h"
write_c_header(blob, hdr, name)
print(f"wrote {hdr} ({len(blob)} B, model {name})")
