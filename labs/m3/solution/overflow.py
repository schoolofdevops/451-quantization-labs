"""Trace one output of a linear layer through integer arithmetic, one stage per line."""

import numpy as np

from quantkit.ref import choose_qparams, quantize

tensors = np.load("shared/data/shared-tensor.npz")
W, X = tensors["W"], tensors["X"]
x_real = np.where(W[0] > 0, 3.28, 0.0).astype(np.float32)    # 3.28 wherever the weight is positive
w_real = W[0]                                    # one row of weights: eight values

x_scale, x_zp, *x_range = choose_qparams(X, bits=8, scheme="asymmetric")
w_scale, w_zp, *w_range = choose_qparams(W, bits=8, scheme="symmetric")
q_x = quantize(x_real, x_scale, x_zp, *x_range)
q_w = quantize(w_real, w_scale, w_zp, *w_range)

x = q_x.astype(np.int16) - x_zp                  # offset subtraction, in a wider type
w = q_w.astype(np.int16) - w_zp
products = x * w
acc = x @ w                                      # the accumulator: one sum of eight products


def line(label, values, note=""):
    print((f"{label:<18}" + "".join(f"{v:>7}" for v in values) + f"   {note}").rstrip())


line("input values", [f"{v:.2f}" for v in x_real])
line("input codes", q_x, f"{q_x.dtype}, zero point {x_zp}")
line("minus zero point", x, x.dtype)
line("weight codes", q_w, f"{q_w.dtype}, zero point {w_zp}")
line("products", products, products.dtype)
print(f"accumulator       {acc}   {acc.dtype}")
print(f"as a real value   {acc * x_scale * w_scale:.4f}   one unit of the sum is {x_scale * w_scale:.8f}")
print(f"float arithmetic  {x_real @ w_real:.4f}")
