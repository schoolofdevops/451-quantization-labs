"""Save one real weight tensor from the course LLM: layer 12 self_attn.q_proj (896 x 896), the tensor module 9 used.

Usage (torch environment of optional section 1):  python -I m10/extract_qproj.py <checkpoint folder> <out.npz>

Reads the pinned checkpoint's safetensors file, converts the bfloat16 values to float32 (exactly: every bfloat16 value
is a float32 value) and writes the array W and a `meta` entry. Does nothing when the output already exists.
Exit codes: 0 done, 2 could not do it.
"""

import json
import sys
from pathlib import Path

import numpy as np

LAYER = "model.layers.12.self_attn.q_proj.weight"


def main(argv):
    if len(argv) != 2:
        print("usage: extract_qproj.py <checkpoint folder> <out.npz>", file=sys.stderr)
        return 2
    source, target = Path(argv[0]) / "model.safetensors", Path(argv[1])
    if target.is_file():
        print(f"{target.name}  {target.stat().st_size:,} bytes  (already in place)")
        return 0
    if not source.is_file():
        print(f"extract_qproj: {source} not found: fetch the checkpoint first", file=sys.stderr)
        return 2
    from safetensors import safe_open
    with safe_open(str(source), "pt") as found:
        w = found.get_tensor(LAYER).float().numpy()
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez(target, W=w, meta=json.dumps({"layer": LAYER, "stored_dtype": "bfloat16", "checkpoint": "qwen2.5-0.5b-instruct"}))
    print(f"{target.name}  {target.stat().st_size:,} bytes  layer 12 self_attn.q_proj  {w.shape[0]} x {w.shape[1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
