"""Cut two real tensors of layer 12 out of the pinned checkpoint, with NumPy only.

Usage (from the labs folder):  uv run python shared/models/extract_layer12.py <model.safetensors> <out.npz>

Reads `model.layers.12.self_attn.q_proj.weight` and `model.layers.12.mlp.down_proj.weight` from the safetensors bytes
(bfloat16 becomes float32 by a 16-bit shift, which is exact) and writes `q_proj` [896, 896], `down_proj` [896, 4864]
and `meta` (the checkpoint's tensor names). Nothing is written when the output already exists.
Exit codes: 0 done, 2 could not do it.
"""

import json
import struct
import sys
from pathlib import Path

import numpy as np

NAMES = {"q_proj": "model.layers.12.self_attn.q_proj.weight", "down_proj": "model.layers.12.mlp.down_proj.weight"}


def read_tensor(path, name):
    """One tensor of a safetensors file as float32 (bfloat16 and float32 files are supported)."""
    with open(path, "rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(size))
        if name not in header:
            raise KeyError(f"{Path(path).name} has no tensor named {name}")
        entry = header[name]
        begin, end = entry["data_offsets"]
        f.seek(8 + size + begin)
        raw = f.read(end - begin)
    if entry["dtype"] == "BF16":
        bits = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
        return bits.view(np.float32).reshape(entry["shape"])
    if entry["dtype"] == "F32":
        return np.frombuffer(raw, dtype=np.float32).reshape(entry["shape"]).copy()
    raise ValueError(f"{name} is stored as {entry['dtype']}; only BF16 and F32 are read here")


def main(argv):
    if len(argv) != 2:
        print("usage: extract_layer12.py <model.safetensors> <out.npz>", file=sys.stderr)
        return 2
    source, out = Path(argv[0]), Path(argv[1])
    if out.is_file():
        print(f"{out}  (already in place)")
        return 0
    if not source.is_file():
        print(f"extract_layer12: {source} not found", file=sys.stderr)
        return 2
    try:
        arrays = {key: read_tensor(source, name) for key, name in NAMES.items()}
    except (KeyError, ValueError) as e:
        print(f"extract_layer12: {e}", file=sys.stderr)
        return 2
    np.savez(out, meta=np.array(json.dumps(NAMES)), **arrays)
    print(f"wrote {out}  q_proj {list(arrays['q_proj'].shape)}  down_proj {list(arrays['down_proj'].shape)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
