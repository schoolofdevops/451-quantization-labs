"""Read the input range stored in an INT8 file and count the tuning images' pixels that fall above it.

usage: python m7/solution/clip_check.py <int8 .onnx>
"""

import sys

import numpy as np
import onnx
from onnx import numpy_helper

CLASSES = ["t-shirt", "trouser", "pullover", "dress", "coat", "sandal", "shirt", "sneaker", "bag", "ankle-boot"]
TUNING = "m7/supplied/tuning.npz"


def main():
    model = onnx.load(sys.argv[1])
    stored = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
    scale = float(stored["image_scale"])               # the scale and zero point of the model input
    zero_point = int(stored["image_zero_point"])

    data = np.load(TUNING)
    images = data["images"].astype(np.float32) / 255   # 2000 tuning images, pixel values 0 to 1
    labels = data["labels"]

    top = scale * (255 - zero_point)                   # code 255 is the largest value the file can store
    print(f"input scale {scale:.8f}, zero point {zero_point}: codes 0 to 255 cover 0.000 to {top:.3f}")
    flat = images.reshape(len(images), -1)
    print(f"{len(images)} tuning images, {flat.size} pixels, above {top:.3f}: {100 * float((flat > top).mean()):.1f}%")
    for c, name in enumerate(CLASSES):
        print(f"  {name:<11}{100 * float((flat[labels == c] > top).mean()):5.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
