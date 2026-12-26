"""Who shares a scale: quantize a weight matrix with one scale per group of weights."""

import math

import numpy as np

from quantkit.ref import dequantize, quantize

SCALE_BYTES = 4                                   # every scale is stored as one FP32 number


def quantize_groups(w, bits, group_size):
    """One scale per `group_size` consecutive weights. Returns the rebuilt weights and the number of scales."""
    qmax = 2 ** (bits - 1) - 1
    groups = w.reshape(-1, group_size)                              # one row per group
    scales = np.abs(groups).max(axis=1, keepdims=True) / qmax       # one scale per group
    scales[scales == 0] = 1.0                                       # a group of zeros: any scale will do
    codes = quantize(groups, scales, 0, -qmax, qmax)
    return dequantize(codes, scales, 0).reshape(len(w), -1), scales.size


def sweep_granularity(w, x, bits, group_sizes):
    """One row per group size: what it costs to store and the error it leaves."""
    y = x @ w.T
    rows = []
    for group_size in group_sizes:
        rebuilt, scale_count = quantize_groups(w, bits, group_size)
        if group_size == w.size:
            granularity = "per-tensor"
        elif group_size == len(w[0]):
            granularity = "per-channel"
        else:
            granularity = "per-group"
        rows.append({
            "granularity": granularity,
            "group_size": group_size,
            "payload_bytes": math.ceil(w.size * bits / 8),
            "metadata_bytes": scale_count * SCALE_BYTES,
            "weight_mse": float(np.mean((w - rebuilt) ** 2)),
            "output_mse": float(np.mean((y - x @ rebuilt.T) ** 2)),
        })
    return rows
