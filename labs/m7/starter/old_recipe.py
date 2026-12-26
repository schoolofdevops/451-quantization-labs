"""The module 5 recipe as it was before module 5 added reduce_range: weights keep all 8 bits.

usage: python m7/starter/old_recipe.py <calibration .npy> <out .onnx>

This is the only file in the course that quantizes without reduce_range=True, and it exists for the optional
section "the same file on another CPU". It is complete: nothing to edit.
"""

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

    def get_next(self):
        if self.position == len(self.images):
            return None
        image = self.images[self.position:self.position + 1]
        self.position += 1
        return {"image": image}


def main():
    calibration, output = sys.argv[1], sys.argv[2]
    reader = ImageReader(np.load(calibration))
    with tempfile.TemporaryDirectory() as scratch:
        model = shutil.copy(MODEL, scratch)    # a private copy: the quantizer writes a file beside its input
        quantize_static(
            model, output, reader,
            quant_format=QuantFormat.QDQ,
            per_channel=True,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            reduce_range=False,                # the setting this file exists to show: weights use all 8 bits
            calibrate_method=CalibrationMethod.MinMax,
        )
    print(f"calibration: {reader.position} images, weights keep 8 bits (reduce_range=False)")
    print(f"wrote {output}  {os.path.getsize(output)} bytes")
    return 0 if reader.position else 1


if __name__ == "__main__":
    logging.getLogger().setLevel(logging.ERROR)
    sys.exit(main())
