"""Quantize one row of the shared weight matrix and print what each value became."""

import numpy as np

from affine import choose_qparams, dequantize, error_report, quantize

BITS = 4

row = np.load("shared/data/shared-tensor.npz")["W"][0]
row[3] = 7.56
SCALE, ZERO_POINT, QMIN, QMAX = choose_qparams(row, bits=BITS, scheme="symmetric", clip=(-0.52, 0.52))
codes = quantize(row, SCALE, ZERO_POINT, QMIN, QMAX)
back = dequantize(codes, SCALE, ZERO_POINT)

print(f"bits {BITS}  scale {SCALE:.2f}  zero point {ZERO_POINT}  codes {QMIN} to {QMAX}")
for value, code, restored in zip(row, codes, back):
    print(f"value {value:>5.2f}  code {code:>4}  back {restored:>5.2f}  error {abs(value - restored):.2f}")
report = error_report(row, SCALE, ZERO_POINT, QMIN, QMAX)
print(f"clipped_count {report['clipped_count']}  rounding_error_max {report['rounding_error_max']:.2f}")
