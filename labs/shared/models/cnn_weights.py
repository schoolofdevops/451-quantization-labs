"""Write the course CNN's weights from its ONNX file to an .npz that the torch environment can read.

Usage (from the labs folder):  uv run python shared/models/cnn_weights.py <cnn-fp32.onnx> <out.npz>

The kit environment has `onnx`; the torch environment of module 10 does not, so it reads this file instead. The output
holds one float32 array per initializer (`0.weight`, `0.bias`, `3.weight`, ... for the CNN) and a `meta` entry with the
ONNX file's sha256 and the parameter count. A second run with the same ONNX file does nothing.
Exit codes: 0 done, 2 could not do it.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def main(argv):
    if len(argv) != 2:
        print("usage: cnn_weights.py <model.onnx> <out.npz>", file=sys.stderr)
        return 2
    source, target = Path(argv[0]), Path(argv[1])
    if not source.is_file():
        print(f"cnn_weights: file not found: {source}", file=sys.stderr)
        return 2
    import onnx
    from onnx import numpy_helper
    sha = hashlib.sha256(source.read_bytes()).hexdigest()
    if target.is_file():
        with np.load(target) as found:
            if "meta" in found.files and json.loads(str(found["meta"])).get("onnx_sha256") == sha:
                print(f"{target.name}  {json.loads(str(found['meta']))['parameters']:,} parameters  "
                      f"from {source.name} {sha[:12]}  (already in place)")
                return 0
    model = onnx.load(str(source))
    arrays = {i.name: numpy_helper.to_array(i).astype(np.float32) for i in model.graph.initializer}
    count = sum(int(a.size) for a in arrays.values())
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez(target, meta=json.dumps({"onnx_sha256": sha, "parameters": count}), **arrays)
    print(f"{target.name}  {count:,} parameters  from {source.name} {sha[:12]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
