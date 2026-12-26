"""Dynamic INT8 quantization of an ONNX model with ONNX Runtime.

usage: python m6/solution/quantize.py <fp32 .onnx> <out .onnx> [--per-channel]
"""

import argparse
import logging
import os
import shutil
import sys
import tempfile

from onnxruntime.quantization import QuantType, quantize_dynamic


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source")
    parser.add_argument("output")
    parser.add_argument("--per-channel", action="store_true")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as scratch:
        source = shutil.copy(args.source, scratch)    # a private copy: the quantizer writes a file beside its input
        quantize_dynamic(source, args.output, weight_type=QuantType.QInt8, per_channel=args.per_channel)

    before = os.path.getsize(args.source)
    after = os.path.getsize(args.output)
    print(f"input   {before} bytes")
    print(f"output  {after} bytes  ({before / after:.2f} times smaller)")
    return 0


if __name__ == "__main__":
    logging.getLogger().setLevel(logging.WARNING)
    sys.exit(main())
