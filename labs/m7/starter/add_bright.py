"""Add one full-brightness training image of a class to the 200 dark calibration images.

usage: python m7/starter/add_bright.py <class name> <out .npy>
"""

import sys

import numpy as np

sys.path.insert(0, "shared/data")
import fashion_mnist as fm

name, out = sys.argv[1], sys.argv[2]
images, labels = fm.load(fm.CACHE, "train")
balanced = fm.calibration_indices(labels, "balanced")          # the 200 images the dark set was made from
first = [i for i in balanced if labels[i] == fm.CLASSES.index(name)][0]
bright = images[first:first + 1].astype(np.float32) / 255
dark = np.load("m7/supplied/calib-narrow.npy")
np.save(out, np.concatenate([dark, bright]))
print(f"{out}: {len(dark)} dark images and one {name} image, largest value {float(bright.max()):.2f}")
