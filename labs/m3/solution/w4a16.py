"""Run the integer layer on every input and compare it with float arithmetic."""

import numpy as np

from intlayer import int_linear
from quantkit.ref import choose_qparams, dequantize, quantize

tensors = np.load("shared/data/shared-tensor.npz")
W, X = tensors["W"], tensors["X"]
bias = np.array([0.50, -0.25, 0.10, -0.40], dtype=np.float32)
y_float = X @ W.T + bias                                    # 16 inputs, 4 outputs each

x_scale, x_zp, *x_range = choose_qparams(X, bits=8, scheme="asymmetric")
w_scale, w_zp, *w_range = choose_qparams(W, bits=8, scheme="symmetric")
y_scale, y_zp, *y_range = choose_qparams(y_float, bits=8, scheme="asymmetric")
q_x = quantize(X, x_scale, x_zp, *x_range)
q_w = quantize(W, w_scale, w_zp, *w_range)

bias_q = np.round(bias / (x_scale * w_scale)).astype(np.int32)   # the bias, in units of the sum

out_scale = x_scale * w_scale / y_scale                     # from units of the sum to output codes
q_y = int_linear(q_x, q_w, bias_q, x_zp, w_zp, out_scale, y_zp)
y_int = dequantize(q_y, y_scale, y_zp)

# The same layer in float arithmetic, on the values the codes stand for.
y_rebuilt = dequantize(q_x, x_scale, x_zp) @ dequantize(q_w, w_scale, w_zp).T + bias
same = int((q_y == quantize(y_rebuilt, y_scale, y_zp, *y_range)).sum())
sqnr = 10 * np.log10(np.mean(y_float ** 2) / np.mean((y_float - y_int) ** 2))

print(f"bias             {bias}")
print(f"bias codes       {bias_q}   {bias_q.dtype}")
print(f"out_scale        {out_scale:.6f}")
print(f"first output     integer path {y_int[0, 0]:.4f}   float arithmetic {y_float[0, 0]:.4f}")
print(f"identical codes  {same} of {q_y.size}   against float arithmetic on the rebuilt values")
print(f"sqnr_db          {sqnr:.2f}   against float arithmetic on the original values")

# W4A16: weights stored as packed 4-bit codes, arithmetic in 16-bit floats.
from intlayer import pack_int4, unpack_int4

scale4, zp4, *range4 = choose_qparams(W, bits=4, scheme="symmetric")
packed = pack_int4(quantize(W, scale4, zp4, *range4).reshape(-1))
w16 = unpack_int4(packed, W.size).reshape(len(W), -1) * np.float16(scale4)
y16 = X.astype(np.float16) @ w16.T + bias.astype(np.float16)
sqnr16 = 10 * np.log10(np.mean(y_float ** 2) / np.mean((y_float - y16) ** 2))

print(f"w4a16            weights {len(packed)} bytes, unpacked to {w16.dtype}   output {y16.dtype}")
print(f"sqnr_db          {sqnr16:.2f}   w4a16 against float arithmetic on the original values")
