"""Static INT8 quantization of the Fashion-MNIST CNN with ONNX Runtime.

usage: python m5/starter/quantize.py <calibration .npy> <out .onnx> [--method minmax|percentile] [--percentile P]
"""

import argparse
import logging
import os
import shutil
import sys
import tempfile

import numpy as np
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                      quantize_static)

MODEL = "shared/models/cnn-fp32.onnx"


class ImageReader(CalibrationDataReader):
    """Hands the calibration images to the quantizer, one per call."""

    def __init__(self, images):
        self.images = images
        self.position = 0
        self.largest = 0.0                     # the largest input value the quantizer has been shown

    def get_next(self):
        # TODO: hand the quantizer the next image, or None when there are none left.
        #   - one image per call, as a dictionary: {"image": <the image>}
        #   - take it with a slice, self.images[i:i + 1], so it stays 1 x 1 x 28 x 28
        #   - move self.position on by one, and keep self.largest up to date
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("calibration")
    parser.add_argument("output")
    parser.add_argument("--method", choices=["minmax", "percentile"], default="minmax")
    parser.add_argument("--percentile", type=float, default=99.999)
    args = parser.parse_args()

    images = np.load(args.calibration)
    reader = ImageReader(images)
    method = CalibrationMethod.MinMax if args.method == "minmax" else CalibrationMethod.Percentile
    with tempfile.TemporaryDirectory() as scratch:
        model = shutil.copy(MODEL, scratch)    # a private copy: the quantizer writes a file beside its input
        quantize_static(
            model, args.output, reader,
            quant_format=QuantFormat.QDQ,
            per_channel=True,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            reduce_range=True,                     # weights keep 7 bits: avoids a 16-bit overflow on some x86-64 CPUs
            calibrate_method=method,
            extra_options={"CalibPercentile": args.percentile},
        )
    print(f"calibration: {reader.position} images, largest input value {reader.largest:.2f}")
    print(f"wrote {args.output}  {os.path.getsize(args.output)} bytes")
    return 0 if reader.position else 1


if __name__ == "__main__":
    logging.getLogger().setLevel(logging.WARNING)
    sys.exit(main())
