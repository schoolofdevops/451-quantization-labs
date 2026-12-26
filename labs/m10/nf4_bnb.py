"""Quantize one tensor with bitsandbytes NF4 (blocks of 64), with and without double quantization, and save the results.

Usage (torch environment of optional section 1):  python -I m10/nf4_bnb.py <tensor.npz> <out.npz>

Writes `nf4` and `nf4_double` (the dequantized tensors) and a `meta` entry with the facts about how the library stores the
constants. `qk ref nf4 --bnb <out.npz>` reads it. Exit codes: 0 done, 2 could not do it.
"""

import inspect
import json
import logging
import sys
import warnings

logging.disable(logging.WARNING)
warnings.filterwarnings("ignore")

import numpy as np
import torch


def main(argv):
    if len(argv) != 2:
        print("usage: nf4_bnb.py <tensor.npz> <out.npz>", file=sys.stderr)
        return 2
    try:
        import bitsandbytes as bnb
        import bitsandbytes.functional as F
        with np.load(argv[0]) as found:
            w = torch.from_numpy(found["W"].astype(np.float32))
        facts = {"bnb_version": bnb.__version__, "blocksize": 64,
                 "default_quant_type": inspect.signature(bnb.nn.Linear4bit).parameters["quant_type"].default}
        out = {}
        for key, double in (("nf4", False), ("nf4_double", True)):
            packed, state = F.quantize_4bit(w, blocksize=64, compress_statistics=double, quant_type="nf4")
            out[key] = F.dequantize_4bit(packed, state).reshape(w.shape).numpy()
            if double:
                facts.update(second_level_dtype=str(state.absmax.dtype).replace("torch.", ""),
                             second_level_blocksize=int(state.state2.blocksize), offset=float(state.offset))
            else:
                facts["packed_bytes"] = int(packed.numel())
        np.savez(argv[1], meta=json.dumps(facts), **out)
    except Exception as e:
        print(f"nf4_bnb: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    print(f"bitsandbytes {facts['bnb_version']}: NF4 in blocks of 64 saved to {argv[1]}")
    print(f"  second-level constants: {facts['second_level_dtype']} in blocks of {facts['second_level_blocksize']}; "
          f"Linear4bit's default quant_type is {facts['default_quant_type']}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
