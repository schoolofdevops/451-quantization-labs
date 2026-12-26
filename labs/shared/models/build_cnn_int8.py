"""Build the INT8 CNN from calibration images: the module 5 recipe, kept in one place.

usage: python shared/models/build_cnn_int8.py <calibration .npy> <out .onnx>

Static quantization with ONNX Runtime: QDQ format, per-channel weights stored as INT8, activations stored as
UINT8, 7-bit weight range (reduce_range=True: the same answer on every CPU), ranges by MinMax. The calibration file holds float32 images [n, 1, 28, 28] in 0 to 1. Prints the size and
the first 12 hex digits of the sha256 of the file it wrote. Exit codes: 0 written, 2 could not build.
"""

import hashlib
import logging
import os
import shutil
import sys
import tempfile

import numpy as np
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                      quantize_static)

MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cnn-fp32.onnx")


class ImageReader(CalibrationDataReader):
    """Hands the calibration images to the quantizer, one per call."""

    def __init__(self, images):
        self.images = images
        self.position = 0

    def get_next(self):
        if self.position == len(self.images):
            return None
        self.position += 1
        return {"image": self.images[self.position - 1:self.position]}


def main(argv):
    if len(argv) != 2:
        print("usage: build_cnn_int8.py <calibration .npy> <out .onnx>", file=sys.stderr)
        return 2
    try:
        images = np.load(argv[0])
    except (OSError, ValueError) as e:
        print(f"build_cnn_int8: could not read {argv[0]}: {e}", file=sys.stderr)
        return 2
    logging.getLogger().setLevel(logging.ERROR)            # the two pre-processing warnings are not news here
    with tempfile.TemporaryDirectory() as scratch:
        # a private copy: the quantizer writes a file beside its input
        model = shutil.copy(MODEL, scratch)
        quantize_static(model, argv[1], ImageReader(images), quant_format=QuantFormat.QDQ, per_channel=True,
                        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                        reduce_range=True, calibrate_method=CalibrationMethod.MinMax)
    with open(argv[1], "rb") as f:
        data = f.read()
    print(f"wrote {argv[1]}  {len(data)} bytes  sha256 {hashlib.sha256(data).hexdigest()[:12]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
