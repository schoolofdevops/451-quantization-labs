"""One scale for a whole weight matrix, then one scale per output channel."""

import numpy as np

from quantkit.ref import dequantize, quantize

tensors = np.load("shared/data/shared-tensor.npz")
W, X = tensors["W"].copy(), tensors["X"]
W[2] *= 10                                       # one large channel: row 2 is now ten times larger
QMAX = 7                                         # 4 bits, symmetric: codes -7 to 7
y = X @ W.T                                      # float arithmetic: 16 inputs, 4 outputs each


def report(label, scales):
    codes = quantize(W, scales, 0, -QMAX, QMAX)
    y_q = X @ dequantize(codes, scales, 0).T
    sqnr = 10 * np.log10((y ** 2).mean(axis=0) / ((y - y_q) ** 2).mean(axis=0))
    print(f"{label}: {np.size(scales)} scale(s)  {np.round(np.ravel(scales), 3)}")
    for channel, (row, db) in enumerate(zip(codes, sqnr)):
        print(f"  channel {channel}  codes" + "".join(f"{c:>4}" for c in row) + f"   output sqnr_db {db:6.2f}")


report("one scale for the tensor", np.abs(W).max() / QMAX)
report("one scale per channel", np.abs(W).max(axis=1, keepdims=True) / QMAX)

# Per-token activation scales: one scale for the whole batch, then one for each input row.
from quantkit.ref import choose_qparams

X_loud = X.copy()
X_loud[5] *= 20                                  # one loud token: row 5 is now twenty times larger
y_loud = X_loud @ W.T


def rebuild(x):
    scale, zero_point, qmin, qmax = choose_qparams(x, bits=8, scheme="asymmetric")
    return dequantize(quantize(x, scale, zero_point, qmin, qmax), scale, zero_point)


for label, count, x_q in (("one scale for the batch", 1, rebuild(X_loud)),
                          ("one scale per token", len(X_loud), np.stack([rebuild(row) for row in X_loud]))):
    error = y_loud - x_q @ W.T
    sqnr = 10 * np.log10((y_loud ** 2).mean(axis=1) / (error ** 2).mean(axis=1))
    print(f"{label}: {count} scale(s)  output_mse {np.mean(error ** 2):.5f}  "
          f"worst token {sqnr.argmin()} at {sqnr.min():.2f} dB  loud token 5 at {sqnr[5]:.2f} dB")
