"""Static INT8 quantization of the Fashion-MNIST CNN, with the layers to keep in float named on the command line.

usage: python m7/solution/requantize.py <calibration .npy> <out .onnx>
           [--method minmax|percentile|entropy] [--percentile P] [--exclude NODE ...]
"""

import argparse
import logging
import os
import shutil
import sys
import tempfile

import numpy as np
import onnx
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                      quantize_static)

MODEL = "shared/models/cnn-fp32.onnx"
METHODS = {"minmax": CalibrationMethod.MinMax, "percentile": CalibrationMethod.Percentile,
           "entropy": CalibrationMethod.Entropy}


class ImageReader(CalibrationDataReader):
    """Hands the calibration images to the quantizer, one per call."""

    def __init__(self, images):
        self.images = images
        self.position = 0
        self.largest = 0.0                     # the largest input value the quantizer has been shown

    def get_next(self):
        if self.position == len(self.images):
            return None
        image = self.images[self.position:self.position + 1]
        self.position += 1
        self.largest = max(self.largest, float(image.max()))
        return {"image": image}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("calibration")
    parser.add_argument("output")
    parser.add_argument("--method", choices=sorted(METHODS), default="minmax")
    parser.add_argument("--percentile", type=float, default=99.999)
    parser.add_argument("--exclude", nargs="*", default=[], metavar="NODE", help="nodes to leave in float")
    args = parser.parse_args()

    nodes = {n.name for n in onnx.load(MODEL).graph.node}
    unknown = [name for name in args.exclude if name not in nodes]
    if unknown:
        print(f"requantize: not a node in this model: {unknown[0]} "
              '(node names look like /0/Conv; qk diff-layers lists them under "read by")', file=sys.stderr)
        return 2

    reader = ImageReader(np.load(args.calibration))
    with tempfile.TemporaryDirectory() as scratch:
        model = shutil.copy(MODEL, scratch)    # a private copy: the quantizer writes a file beside its input
        quantize_static(
            model, args.output, reader,
            quant_format=QuantFormat.QDQ,
            per_channel=True,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            reduce_range=True,                     # weights keep 7 bits: avoids a 16-bit overflow on some x86-64 CPUs
            calibrate_method=METHODS[args.method],
            nodes_to_exclude=args.exclude,
            extra_options={"CalibPercentile": args.percentile},
        )
    print(f"calibration: {reader.position} images, largest input value {reader.largest:.2f}")
    print(f"left in float: {', '.join(args.exclude) if args.exclude else 'none'}")
    print(f"wrote {args.output}  {os.path.getsize(args.output)} bytes")
    return 0 if reader.position else 1


if __name__ == "__main__":
    logging.getLogger().setLevel(logging.ERROR)
    sys.exit(main())
