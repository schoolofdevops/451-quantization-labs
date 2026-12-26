"""Quantize one row of the shared weight matrix and print what each value became."""

import numpy as np

from affine import dequantize, quantize

BITS = 4
SCALE = 0.27
ZERO_POINT = 0
QMIN, QMAX = -(2 ** (BITS - 1)), 2 ** (BITS - 1) - 1

row = np.load("shared/data/shared-tensor.npz")["W"][0]
codes = quantize(row, SCALE, ZERO_POINT, QMIN, QMAX)
back = dequantize(codes, SCALE, ZERO_POINT)

print(f"bits {BITS}  scale {SCALE}  zero point {ZERO_POINT}  codes {QMIN} to {QMAX}")
for value, code, restored in zip(row, codes, back):
    print(f"value {value:>5.2f}  code {code:>4}  back {restored:>5.2f}  error {abs(value - restored):.2f}")
