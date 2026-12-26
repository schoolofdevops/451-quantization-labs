"""Dynamic INT8 quantization of an ONNX model with ONNX Runtime.

usage: python m6/starter/quantize.py <fp32 .onnx> <out .onnx> [--per-channel]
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

    # TODO: quantize the model with one call to quantize_dynamic.
    #   - work inside tempfile.TemporaryDirectory() and shutil.copy(args.source, ...) the FP32 file into it:
    #     the quantizer writes a file beside its input, so give it a private copy
    #   - first argument that copy, second the output file
    #   - weight_type=QuantType.QInt8 and per_channel=args.per_channel
    #   - there is no calibration data to pass: dynamic quantization does not use any
    raise SystemExit("quantize.py: the quantize_dynamic call is missing, see the TODO")

    before = os.path.getsize(args.source)
    after = os.path.getsize(args.output)
    print(f"input   {before} bytes")
    print(f"output  {after} bytes  ({before / after:.2f} times smaller)")
    return 0


if __name__ == "__main__":
    logging.getLogger().setLevel(logging.WARNING)
    sys.exit(main())
