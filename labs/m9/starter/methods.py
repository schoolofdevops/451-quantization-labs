"""Quantizers for one layer: round to nearest, GPTQ and AWQ. Fill in the three TODO places.

A weight matrix w is [out_features, in_features]; the layer computes x @ w.T. Every function returns the weights the
4-bit codes stand for, on a grid of codes -8 to 7 with one scale per group of 128 inputs (largest magnitude / 7.5).
"""

import numpy as np
from quantkit.ref.granularity import quantize_groups


def rtn(w, group_size=128):
    """Round every weight to the nearest point of its group's grid."""
    return quantize_groups(w, 4, group_size, full_range=True)[0]


def gptq(w, x, group_size=128, damp=0.01, step=None):
    """Round the columns one at a time; move each rounding error onto the columns not yet rounded."""
    w = np.array(w, dtype=np.float32)
    n = w.shape[1]
    h = 2 * x.astype(np.float64).T @ x.astype(np.float64) / len(x)    # how the output reacts to each weight
    h += damp * np.diag(h).mean() * np.eye(n)                          # damping keeps the inverse stable
    u = np.linalg.cholesky(np.linalg.inv(h)).T                         # upper Cholesky factor of the inverse
    q = np.zeros_like(w)
    for j in range(n):
        if step is not None:                                           # one fixed scale (the two-input example)
            scale = np.float32(step)
        elif j % group_size == 0:                                      # a group's scale is fixed at its first column
            scale = np.abs(w[:, j:j + group_size]).max(axis=1) / 7.5
            scale[scale == 0] = 1.0
        q[:, j] = np.clip(np.round(w[:, j] / scale), -8, 7) * scale
        # TODO 1: err = the rounding error of column j (w[:, j] - q[:, j]) divided by u[j, j]
        # TODO 2: subtract np.outer(err, u[j, j:]) from the columns j and later of w
        raise NotImplementedError("write the two lines of the GPTQ update")
    return q


def apply_scale(w, x, s):
    """Scale input channel j of the weight up by s[j] and the input's channel j down by s[j]."""
    # TODO 3: return the scaled weight and the scaled input, so that the float layer does not change
    raise NotImplementedError("write the scaling")


def awq(w, x, group_size=128, grid=20):
    """Try 20 values of alpha; scale each input channel by mean|x|^alpha; keep the alpha with the least output error."""
    y = x @ w.T
    mean = np.maximum(np.abs(x).mean(axis=0), 1e-5)
    best = None
    for k in range(grid):
        s = mean ** (k / grid)
        s = s / np.sqrt(s.max() * s.min())
        ws, xs = apply_scale(w, x, s)
        error = np.mean((xs @ rtn(ws, group_size).T - y) ** 2)
        if best is None or error < best[0]:
            best = (error, k / grid, s)
    _, alpha, s = best
    return rtn(apply_scale(w, x, s)[0], group_size) / s, alpha, s
