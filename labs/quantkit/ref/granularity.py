"""Who shares a scale: one for the tensor, one per output channel, or one per group of weights.

A weight matrix is [out_features, in_features]. A group is `group_size` consecutive weights of one row,
so one number covers every case:

    group_size = number of weights in the matrix   one scale for the tensor     per-tensor
    group_size = in_features                       one scale per row            per-channel
    group_size = a divisor of in_features          several scales per row       per-group

Every group is quantized symmetrically from its own largest magnitude. Storage is counted as the codes
(the payload) plus one stored scale per group (the metadata); a symmetric scheme stores no zero point.

These are the reference versions of the functions written in module 4. Later labs import them from here.
"""

import math

import numpy as np

from quantkit.ref.affine import choose_qparams, dequantize, quantize

SCALE_BYTES = 4                                   # one FP32 scale per group


def _granularity(w, group_size):
    if group_size == w.size:
        return "per-tensor"
    if group_size == w.shape[1]:
        return "per-channel"
    return "per-group"


def quantize_groups(w, bits, group_size, full_range=False):
    """Quantize w with one scale per `group_size` consecutive weights and rebuild it.

    Returns (rebuilt, scale_count): the weights the codes stand for, as float32 in the shape of w, and how
    many scales were needed. A group that is all zeros gets scale 1.0.

    The default grid is module 4's: codes -(2^(bits-1) - 1) to 2^(bits-1) - 1 and scale = largest magnitude / that
    top code (-7 to 7 and / 7 at 4 bits). With `full_range=True` the grid uses every code, -2^(bits-1) to
    2^(bits-1) - 1 (-8 to 7), and the scale is the largest magnitude / (2^(bits-1) - 0.5) (/ 7.5): the rule of the
    compressed-tensors format. The division and the rounding happen in float32.
    """
    if not 2 <= bits <= 8:
        raise ValueError(f"bits must be between 2 and 8, got {bits}")
    w = np.asarray(w, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"the weights must be a matrix [out_features, in_features], got {w.ndim} dimensions")
    if group_size != w.size and (group_size < 1 or w.shape[1] % group_size):
        raise ValueError(f"group size {group_size} neither covers the tensor ({w.size} weights) "
                         f"nor divides a row of {w.shape[1]} weights")
    qmax = 2 ** (bits - 1) - 1
    groups = w.reshape(-1, group_size)                              # one row per group
    top = np.float32(2 ** (bits - 1) - 0.5) if full_range else qmax
    qmin = -(qmax + 1) if full_range else -qmax
    scales = np.abs(groups).max(axis=1, keepdims=True) / top        # one scale per group, float32
    scales[scales == 0] = 1.0
    codes = quantize(groups, scales, 0, qmin, qmax)
    return dequantize(codes, scales, 0).reshape(w.shape), int(scales.size)


def sweep_granularity(w, x, bits, group_sizes, scale_bytes=SCALE_BYTES):
    """One row per group size: who shares a scale, what it costs to store, and the error it leaves.

    Keys: granularity, group_size, payload_bytes, metadata_bytes, weight_mse, output_mse. The output error
    is that of x @ w.T, so it depends on the inputs given. The payload is rounded up to whole bytes.
    """
    w, x = np.asarray(w, dtype=np.float32), np.asarray(x, dtype=np.float32)
    y = x @ w.T
    rows = []
    for group_size in group_sizes:
        rebuilt, scale_count = quantize_groups(w, bits, group_size)
        rows.append({
            "granularity": _granularity(w, group_size),
            "group_size": int(group_size),
            "payload_bytes": math.ceil(w.size * bits / 8),
            "metadata_bytes": scale_count * scale_bytes,
            "weight_mse": float(np.mean((w - rebuilt) ** 2)),
            "output_mse": float(np.mean((y - x @ rebuilt.T) ** 2)),
        })
    return rows


def quantize_tokens(x, bits=8, per_token=True):
    """Quantize activations [tokens, features] with unsigned asymmetric codes and rebuild them.

    One scale and zero point for the whole batch, or one pair per token (per row). Returns
    (rebuilt, scale_count).
    """
    x = np.asarray(x, dtype=np.float32)

    def rebuild(values):
        scale, zero_point, qmin, qmax = choose_qparams(values, bits=bits, scheme="asymmetric", signed=False)
        return dequantize(quantize(values, scale, zero_point, qmin, qmax), scale, zero_point)

    if not per_token:
        return rebuild(x), 1
    return np.stack([rebuild(row) for row in x]), int(x.shape[0])
