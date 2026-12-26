"""Affine quantization: a real value becomes a small integer code and back.

    code  = clamp(round(value / scale) + zero_point, qmin, qmax)
    value ~ scale * (code - zero_point)

These are the reference versions of the four functions written in module 2. Later labs import them
from here. They cover 2 to 8 bits, so every code fits in one byte.
"""

import numpy as np


def choose_qparams(x, bits=8, scheme="asymmetric", signed=True, clip=None):
    """Return (scale, zero_point, qmin, qmax) for the tensor x.

    The range is the min and max of x, or `clip` when given, widened to contain 0 so that 0 is exact.
    An all-zero tensor gives scale 1.0 and zero_point 0.
    """
    if not 2 <= bits <= 8:
        raise ValueError(f"bits must be between 2 and 8, got {bits}")
    if scheme not in ("symmetric", "asymmetric"):
        raise ValueError(f"scheme must be 'symmetric' or 'asymmetric', got '{scheme}'")
    x = np.asarray(x, dtype=np.float32)
    lo, hi = clip if clip is not None else (float(x.min()), float(x.max()))
    lo, hi = min(float(lo), 0.0), max(float(hi), 0.0)
    qmin, qmax = (-(2 ** (bits - 1)), 2 ** (bits - 1) - 1) if signed else (0, 2 ** bits - 1)
    if scheme == "symmetric" and signed:
        qmin = -qmax                      # -127 to 127: the same number of codes on each side of 0
    if lo == hi:                          # every value is 0: there is no range to divide
        return 1.0, 0, qmin, qmax
    if scheme == "symmetric":
        return max(abs(lo), abs(hi)) / qmax, 0, qmin, qmax
    scale = (hi - lo) / (qmax - qmin)
    return scale, int(round(qmin - lo / scale)), qmin, qmax


def quantize(x, scale, zero_point, qmin, qmax):
    """Integer codes: round(x / scale) + zero_point, clamped to [qmin, qmax]. Rounding is half to even."""
    q = np.round(np.asarray(x, dtype=np.float32) / scale) + zero_point
    return np.clip(q, qmin, qmax).astype(np.int8 if qmin < 0 else np.uint8)


def dequantize(q, scale, zero_point):
    """Real values, as float32: scale * (q - zero_point)."""
    return (scale * (np.asarray(q).astype(np.float32) - zero_point)).astype(np.float32)


def error_report(x, scale, zero_point, qmin, qmax):
    """Rounding error and clipping, reported apart, with the overall error of the tensor.

    rounding_error_max  largest error among the values that stayed inside the range
    clipped_count       how many values fell outside the range and were clamped
    mse                 mean squared error over every value
    sqnr_db             signal-to-quantization-noise ratio in decibels (infinite when mse is 0)
    """
    x = np.asarray(x, dtype=np.float32)
    raw = np.round(x / scale) + zero_point
    clipped = (raw < qmin) | (raw > qmax)
    error = np.abs(x - dequantize(quantize(x, scale, zero_point, qmin, qmax), scale, zero_point))
    mse = float(np.mean(error ** 2))
    return {
        "rounding_error_max": float(error[~clipped].max()) if (~clipped).any() else 0.0,
        "clipped_count": int(clipped.sum()),
        "mse": mse,
        "sqnr_db": float(10 * np.log10(np.mean(x ** 2) / mse)) if mse > 0 else float("inf"),
    }
