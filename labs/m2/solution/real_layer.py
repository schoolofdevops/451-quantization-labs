"""Quantize one real layer of the classifier and compare with what its INT8 file stores."""

import numpy as np

from affine import choose_qparams, quantize

layer = np.load("m2/supplied/classifier-layer.npz")
weight = layer["weight"]

scale, zero_point, qmin, qmax = choose_qparams(weight, bits=8, scheme="symmetric")
codes = quantize(weight, scale, zero_point, qmin, qmax)

print(f"weights       {len(weight)} x {len(weight[0])}, from {weight.min():.4f} to {weight.max():.4f}")
print(f"your scale    {scale:.10f}  zero point {zero_point}")
print(f"stored scale  {float(layer['stored_scale']):.10f}  zero point {int(layer['stored_zero_point'])}")
print(f"identical codes  {int((codes == layer['stored_codes']).sum())} of {codes.size}")
