"""Toy mechanisms of four quantization methods, small enough to read: round to nearest, GPTQ, AWQ and SmoothQuant.

All four work on one linear layer. A weight matrix is [out_features, in_features]; the inputs are [rows, in_features]
and the layer computes `x @ w.T`. "Toy" means one layer, no layer norm folding and none of the speed work the
maintained libraries add; the mechanism itself follows the method section of each paper.

  RTN         round every weight to the nearest point of the grid. No data.
  GPTQ        round the columns one at a time and move each rounding error onto the columns not yet rounded, so the
              layer's output stays close (arXiv 2210.17323, equation 2). The Hessian is 2 X^T X, so it needs inputs.
  AWQ         scale the input channels that carry large activations up before rounding and divide the input by the
              same scale, so the float layer is unchanged (arXiv 2306.00978, section 3.2). The scale is
              mean|x|^alpha and alpha comes from a grid search on the inputs.
  SmoothQuant the same exact rescaling aimed at int8 activations: s_j = max|x_j|^a / max|w_j|^(1-a)
              (arXiv 2211.10438, equation 4).

The 4-bit grid is the full-range one of `quantize_groups(..., full_range=True)`: codes -8 to 7, one scale per
group of 128 inputs, scale = largest magnitude / 7.5, rounded in float32.
"""

import numpy as np

from quantkit.ref.granularity import quantize_groups

GROUP = 128
LOW, HIGH = -8, 7                                         # the 4-bit codes of the full-range grid
TOP = np.float32(7.5)


def rtn(w, group_size=GROUP):
    """Round every weight to the nearest point of its group's grid. Returns the weights the codes stand for."""
    return quantize_groups(w, 4, group_size, full_range=True)[0]


def rtn_step(w, step):
    """Round to the nearest multiple of `step`: the whole-number grid of the two-input example."""
    w = np.asarray(w, dtype=np.float32)
    return (np.round(w / np.float32(step)) * np.float32(step)).astype(np.float32)


def gptq(w, x, group_size=GROUP, damp=0.01, step=None, trace=None):
    """GPTQ on one layer: returns the weights the codes stand for.

    The Hessian is 2 X^T X / rows in float64, damped by `damp` times its mean diagonal. Columns are rounded in
    order. A group's scale is fixed when the group's first column is reached (largest magnitude / 7.5 of the
    weights as they are then). With `step` every weight uses that one scale instead (the two-input example).
    A list given as `trace` receives one (column, rounded value, error, weights after the update) for the first
    row at every column, so the steps can be printed.
    """
    w = np.array(w, dtype=np.float32)
    x64 = np.asarray(x, dtype=np.float64)
    n = w.shape[1]
    h = 2 * x64.T @ x64 / len(x64)
    h += damp * np.diag(h).mean() * np.eye(n)
    u = np.linalg.cholesky(np.linalg.inv(h)).T            # upper Cholesky factor of the inverse Hessian
    q = np.zeros_like(w)
    scale = np.float32(step) if step is not None else None
    for j in range(n):
        if step is None and j % group_size == 0:
            scale = np.abs(w[:, j:j + group_size]).max(axis=1) / TOP
            scale[scale == 0] = 1.0
        q[:, j] = np.clip(np.round(w[:, j] / scale), LOW, HIGH) * scale
        error0 = w[0, j] - q[0, j]
        err = (w[:, j] - q[:, j]) / u[j, j]                # the rounding error, in units of the Cholesky diagonal
        w[:, j:] -= np.outer(err, u[j, j:])                # spread it over this and the later columns
        if trace is not None:
            trace.append((j, float(q[0, j]), float(error0), w[0].copy()))
    return q


def apply_scale(w, x, s):
    """Scale input channel j of the weight up by s[j] and divide the input's channel j by s[j]: same float layer."""
    return w * s, x / s


def awq_scales(x, alpha):
    """AWQ's per-channel scale: mean|x|^alpha, divided by sqrt(max * min) so the scales sit around 1."""
    mean = np.maximum(np.abs(np.asarray(x, dtype=np.float32)).mean(axis=0), 1e-5)
    s = mean ** np.float32(alpha)
    return (s / np.sqrt(s.max() * s.min())).astype(np.float32)


def awq(w, x, group_size=GROUP, grid=20, scale_fn=apply_scale):
    """AWQ on one layer. Returns (weights the codes stand for, chosen alpha, scales).

    Tries alpha = 0, 1/grid, ..., (grid - 1)/grid and keeps the one with the smallest output error on x. The
    returned weights are rtn(w * s) / s: rounded on the scaled grid, then scaled back, so they act on the
    original input. `scale_fn` is the function that applies the scale (the learner's, in the lab).
    """
    w = np.asarray(w, dtype=np.float32)
    x = np.asarray(x, dtype=np.float32)
    y = x @ w.T
    best = None
    for k in range(grid):
        s = awq_scales(x, k / grid)
        ws, xs = scale_fn(w, x, s)
        error = float(np.mean((xs @ rtn(ws, group_size).T - y) ** 2))
        if best is None or error < best[0]:
            best = (error, k / grid, s)
    _, alpha, s = best
    ws, _ = scale_fn(w, x, s)
    return (rtn(ws, group_size) / s).astype(np.float32), alpha, s


def equivalence(w, x, s, scale_fn=apply_scale):
    """How far scaling changes the float layer: (largest absolute difference, the same over the largest output).

    Computed in float64, so rounding noise is about 1e-16 for a correct `scale_fn`.
    """
    w, x, s = (np.asarray(a, dtype=np.float64) for a in (w, x, s))
    ws, xs = scale_fn(w, x, s)
    reference = x @ w.T
    difference = float(np.abs(xs @ ws.T - reference).max())
    return difference, difference / float(np.abs(reference).max())


def smooth_scales(w, x, alpha):
    """SmoothQuant equation 4: s_j = max|x_j|^alpha / max|w_j|^(1 - alpha), per input channel j."""
    x_max = np.abs(np.asarray(x, dtype=np.float64)).max(axis=0)
    w_max = np.abs(np.asarray(w, dtype=np.float64)).max(axis=0)
    return np.maximum(x_max ** alpha / w_max ** (1 - alpha), 1e-5)


def _int8_rows(a):
    """Symmetric int8 along the last axis, one scale per row, rebuilt as floats (float64)."""
    a = np.asarray(a, dtype=np.float64)
    scale = np.abs(a).max(axis=-1, keepdims=True) / 127
    scale[scale == 0] = 1.0
    return np.clip(np.round(a / scale), -127, 127) * scale


def w8a8_output(w, x):
    """x @ w.T with int8 activations (one scale per token) and int8 weights (one scale per output channel)."""
    return _int8_rows(x) @ _int8_rows(w).T


def _db(signal, error):
    error = float(np.sum(error ** 2))
    return float(10 * np.log10(float(np.sum(signal ** 2)) / error)) if error > 0 else float("inf")


def w8a8_sqnr_db(w, x, x_ref=None, w_ref=None):
    """Output SQNR in dB of the W8A8 layer made from (w, x) against the float layer x_ref @ w_ref.T."""
    x_ref = x if x_ref is None else x_ref
    w_ref = w if w_ref is None else w_ref
    reference = np.asarray(x_ref, dtype=np.float64) @ np.asarray(w_ref, dtype=np.float64).T
    return _db(reference, w8a8_output(w, x) - reference)


def output_mse(w, w_q, x):
    """Mean squared error of the layer's output when w is replaced by w_q."""
    x = np.asarray(x, dtype=np.float64)
    return float(np.mean((x @ np.asarray(w_q, dtype=np.float64).T - x @ np.asarray(w, dtype=np.float64).T) ** 2))


def output_sqnr_db(w, w_q, x):
    """Output energy over output-error energy, in dB: how close the quantized layer's output is to the float one."""
    x = np.asarray(x, dtype=np.float32)
    y = x @ np.asarray(w, dtype=np.float32).T
    return _db(y.astype(np.float64), (x @ np.asarray(w_q, dtype=np.float32).T - y).astype(np.float64))


def weight_mse(w, w_q):
    return float(np.mean((np.asarray(w, dtype=np.float64) - np.asarray(w_q, dtype=np.float64)) ** 2))


def two_input():
    """The example of the GPTQ idea: two inputs that move together, one weight row [0.4, 0.4].

    Returns (x, w): x is [2000, 2] with x2 = x1 + 0.1 * noise (correlation 0.995), w is [[0.4, 0.4]]. Seed 451.
    """
    rng = np.random.default_rng(451)
    x1 = rng.normal(size=2000)
    x = np.stack([x1, x1 + 0.1 * rng.normal(size=2000)], axis=1)
    return x, np.array([[0.4, 0.4]])
