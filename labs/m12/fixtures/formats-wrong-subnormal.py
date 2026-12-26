"""FIXTURE for the kit tests: decode treats exponent field 0 like a normal number (no subnormals).

A float format is a sign bit, some exponent bits and some mantissa bits. Run

    uv run qk ref grid --impl m12/starter/formats.py

to compare your decode with the kit's on every code, and

    uv run qk ref formats m12/supplied/layer12.npz --key q_proj down_proj --impl m12/starter/formats.py ...

to compare your two block-scale rules.
"""

import numpy as np

# name: (exponent bits, mantissa bits, bias)
FORMATS = {"e2m1": (2, 1, 1), "e4m3": (4, 3, 7), "e5m2": (5, 2, 15)}
# E4M3 ("fn"): the all-ones code (0x7F, 0xFF) is NaN, there is no infinity.
# E5M2 ("ieee"): exponent all ones is Inf (mantissa 0) or NaN. E2M1: every code is a number.
SPECIAL = {"e2m1": "none", "e4m3": "fn", "e5m2": "ieee"}


def values(name):
    """Every code of a format as a value, special codes applied (given: it calls your decode)."""
    exp_bits, man_bits, bias = FORMATS[name]
    out = []
    for code in range(1 << (1 + exp_bits + man_bits)):
        value = decode(code, exp_bits, man_bits, bias)
        exponent, mantissa = (code >> man_bits) & ((1 << exp_bits) - 1), code & ((1 << man_bits) - 1)
        if SPECIAL[name] == "fn" and exponent == (1 << exp_bits) - 1 and mantissa == (1 << man_bits) - 1:
            value = float("nan")
        if SPECIAL[name] == "ieee" and exponent == (1 << exp_bits) - 1:
            value = float("nan") if mantissa else (-float("inf") if code >> (exp_bits + man_bits) else float("inf"))
        out.append(value)
    return np.array(out)


def nearest(x, grid):
    """Round x to the nearest value of an ascending grid of non-negative values (given)."""
    grid = np.asarray(grid)
    return grid[np.abs(np.asarray(x)[..., None] - grid).argmin(axis=-1)]


def decode(code, exp_bits, man_bits, bias):
    """The value of one code. Bit layout: sign | exponent field | mantissa field.
    Exponent field 0 is subnormal: no leading 1, and the exponent is 1 - bias. Otherwise there is a leading 1."""
    sign = -1.0 if (code >> (exp_bits + man_bits)) & 1 else 1.0
    exponent = (code >> man_bits) & ((1 << exp_bits) - 1)
    mantissa = code & ((1 << man_bits) - 1)
    if exponent == 0:
        return sign * 2.0 ** (exponent - bias) * (1 + mantissa / 2 ** man_bits)
    return sign * 2.0 ** (exponent - bias) * (1 + mantissa / 2 ** man_bits)


def mx_scale_exponent(block_amax):
    """OCP MX v1.0 for E2M1 elements: floor(log2(largest magnitude)) minus 2 (the largest E2M1 power of two is 2 ** 2)."""
    return np.floor(np.log2(block_amax)) - 2


def nvfp4_scales(block_amax, tensor_amax):
    """s_enc = 6 * 448 / tensor_amax, and block_scale = block_amax / 6 * s_enc (the kit rounds it to E4M3)."""
    s_enc = np.float32(6 * 448) / np.float32(tensor_amax)
    return s_enc, np.asarray(block_amax, dtype=np.float32) / np.float32(6) * s_enc
