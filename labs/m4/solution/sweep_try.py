"""Sweep who shares a scale on a small matrix: storage and error side by side."""

import numpy as np

from granularity import sweep_granularity

tensors = np.load("shared/data/shared-tensor.npz")
W, X = tensors["W"].copy(), tensors["X"]
W[2] *= 10                                       # the large channel from Part A

rows = sweep_granularity(W, X, bits=4, group_sizes=[32, 8, 4, 2, 1])
X_unusual = np.roll(X, 1, axis=1)                # the same values, every feature one column to the right
unusual = sweep_granularity(W, X_unusual, bits=4, group_sizes=[32, 8, 4, 2, 1])

print(f"{'granularity':<12}{'group size':>11}{'bytes':>7}{'weight_mse':>12}{'output_mse':>12}{'on unusual':>12}")
for row, other in zip(rows, unusual):
    stored = row["payload_bytes"] + row["metadata_bytes"]
    print(f"{row['granularity']:<12}{row['group_size']:>11}{stored:>7}"
          f"{row['weight_mse']:>12.5f}{row['output_mse']:>12.5f}{other['output_mse']:>12.5f}")
print(f"the same {W.size} weights as FP32: {4 * W.size} bytes")
