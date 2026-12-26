"""NF4 in NumPy: the 16-value codebook built from normal quantiles, quantization in blocks, and a plain 4-bit grid.

The codebook follows the QLoRA paper (Appendix E lists its values): quantiles of N(0, 1) at `linspace(offset, 0.5, 9)`
(8 positive values) and `linspace(offset, 0.5, 8)` (7 negative values), plus an exact zero, divided by the largest
magnitude. `offset` 0.9677083 is bitsandbytes's default. Arithmetic is float32, as in the library.
"""

from statistics import NormalDist

import numpy as np

# The 16 values printed in Appendix E of the QLoRA paper (arXiv 2305.14314).
PAPER = np.array([-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635,
                  -0.18477343022823334, -0.09105003625154495, 0.0, 0.07958029955625534, 0.16093020141124725,
                  0.24611230194568634, 0.33791524171829224, 0.44070982933044434, 0.5626170039176941,
                  0.7229568362236023, 1.0])
OFFSET = 0.9677083
BLOCK = 64
SECOND_LEVEL_BLOCK = 256


def codebook(offset=OFFSET):
    normal = NormalDist()
    positive = [normal.inv_cdf(p) for p in np.linspace(offset, 0.5, 9)[:-1]]
    negative = [-normal.inv_cdf(p) for p in np.linspace(offset, 0.5, 8)[:-1]]
    values = np.array(sorted(positive + negative + [0.0]))
    return values / np.abs(values).max()


def _blocks(w, block):
    flat = np.asarray(w, dtype=np.float32).reshape(-1)
    if flat.size % block:
        raise ValueError(f"{flat.size} values do not divide into blocks of {block}")
    return flat.reshape(-1, block)


def quantize_nf4(w, book, block=BLOCK):
    """Block by block: divide by the block's largest magnitude, take the nearest codebook value, multiply back."""
    flat = _blocks(w, block)
    book = np.asarray(book, dtype=np.float32)
    absmax = np.abs(flat).max(axis=1, keepdims=True)
    scaled = flat / absmax
    index = np.abs(scaled[..., None] - book).argmin(axis=-1)
    return (book[index] * absmax).reshape(np.shape(w)).astype(np.float32)


def quantize_int4(w, block=BLOCK):
    """A plain 4-bit integer grid (codes -8 to 7, scale absmax / 7) with the same blocks."""
    flat = _blocks(w, block)
    scale = np.abs(flat).max(axis=1, keepdims=True) / np.float32(7)
    return (np.clip(np.round(flat / scale), -8, 7) * scale).reshape(np.shape(w)).astype(np.float32)


def mse(w, wq):
    return float(np.mean((np.asarray(wq, dtype=np.float64) - np.asarray(w, dtype=np.float64)) ** 2))


def sqnr_db(w, wq):
    return float(10 * np.log10(np.mean(np.asarray(w, dtype=np.float64) ** 2) / mse(w, wq)))


def constant_bits(count, block=BLOCK):
    """Bits per parameter spent on the block constants: (single, double), the paper's formula and the counts."""
    blocks = count // block
    single = blocks * 32 / count
    double = (blocks * 8 + (blocks // SECOND_LEVEL_BLOCK) * 32) / count
    return single, double


def codebook_report(book):
    """(negative, zero, positive counts, largest difference from the paper's list or None)."""
    book = np.asarray(book, dtype=np.float64)
    counts = (int((book < 0).sum()), int((book == 0).sum()), int((book > 0).sum()))
    diff = float(np.abs(book - PAPER).max()) if book.shape == PAPER.shape else None
    return counts, diff


def merge_update(w, ratio, seed=451, rank=16, block=BLOCK):
    """A seeded rank-`rank` update whose mean magnitude is `ratio` times the rough NF4 step of `w`.

    The rough step is the mean block absmax divided by 7.5. Returns an update shaped like `w`.
    """
    w = np.asarray(w, dtype=np.float32)
    step = float(np.abs(_blocks(w, block)).max(axis=1).mean() / 7.5)
    rng = np.random.default_rng(seed)
    left = rng.standard_normal((w.shape[0], rank))
    right = rng.standard_normal((rank, w.shape[1]))
    delta = left @ right
    mean_abs = float(np.abs(delta).mean())
    return (delta * (ratio * step / mean_abs)).astype(np.float32)
