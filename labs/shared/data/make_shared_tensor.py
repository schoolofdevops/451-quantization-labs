"""Make the shared tensor: one small weight matrix and one input batch.

Usage (from the labs folder):  uv run python shared/data/make_shared_tensor.py

The same two arrays are used in modules 2, 3, 4 and 9 and are drawn on the slides, so every value has
two decimals. The file shared-tensor.npz is committed; run this script only to rebuild it.

  W  4 x 8, [out_features, in_features]. Row 0 is set by hand and holds one outlier, 1.89, which is
     the largest value of the whole matrix. Rows 1 to 3 have a small, a medium and a large spread.
  X  16 x 8, a batch of 16 inputs as they look after a ReLU: never negative, many exact zeros, and
     columns of different size.
"""

from pathlib import Path

import numpy as np

SEED = 451
ROW_0 = [0.42, -0.31, 0.05, 1.89, -0.08, 0.27, -0.52, 0.12]
ROW_SPREAD = {1: 0.06, 2: 0.4, 3: 0.9}
COLUMN_SIZE = [0.5, 1.0, 2.0, 0.3, 1.0, 4.0, 0.8, 1.5]


def make():
    rng = np.random.default_rng(SEED)
    w = np.zeros((4, 8), dtype=np.float32)
    w[0] = ROW_0
    for row, spread in ROW_SPREAD.items():
        w[row] = np.clip(np.round(rng.normal(0, spread, 8), 2), -1.6, 1.6)
    x = np.round(np.maximum(rng.normal(0.3, 1.0, (16, 8)) * np.array(COLUMN_SIZE), 0), 2).astype(np.float32)
    return {"W": w, "X": x}


if __name__ == "__main__":
    target = Path(__file__).with_name("shared-tensor.npz")
    np.savez(target, **make())
    print(f"wrote {target.name}: W {make()['W'].shape}, X {make()['X'].shape}")
