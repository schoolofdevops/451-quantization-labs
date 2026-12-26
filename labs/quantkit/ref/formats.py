"""Value grids and block quantizers for the narrow formats of module 12, in plain NumPy.

Every float format here is three fields (sign, exponent, mantissa) and a bias. `decode` turns one code into a value;
`minifloat_values` applies the format's special codes to every code. The block quantizers are fake quantization: they
return the dequantized tensor and the bits per value including the scales, so the error can be measured.

The kit does not import `ml_dtypes`; its tests compare these grids with it.
"""

import numpy as np

from quantkit.ref import nf4 as nf4_ref

# name: (exponent bits, mantissa bits, bias)
FORMATS = {"e2m1": (2, 1, 1), "e4m3": (4, 3, 7), "e5m2": (5, 2, 15)}
# What each format does with the top of its code range.
SPECIAL = {"e2m1": "none", "e4m3": "fn", "e5m2": "ieee"}
MAX_FINITE = {"e2m1": 6.0, "e4m3": 448.0, "e5m2": 57344.0}

# The labels `qk ref formats` quantizes to, in the order it prints them.
LABELS = ("int4", "nf4", "fp4-e2m1", "mxfp4", "mxfp4-roundup", "nvfp4", "int8", "fp8-e4m3", "fp8-e5m2", "mxfp8",
          "int8-tensor", "fp8-e4m3-tensor", "fp8-e5m2-tensor", "fp8-e4m3-noscale")


def decode(code, exp_bits, man_bits, bias):
    """The value of one code: sign, exponent field, mantissa field. Exponent field 0 is subnormal (no leading 1)."""
    sign = -1.0 if (code >> (exp_bits + man_bits)) & 1 else 1.0
    exponent = (code >> man_bits) & ((1 << exp_bits) - 1)
    mantissa = code & ((1 << man_bits) - 1)
    if exponent == 0:
        return sign * 2.0 ** (1 - bias) * mantissa / 2 ** man_bits
    return sign * 2.0 ** (exponent - bias) * (1 + mantissa / 2 ** man_bits)


def apply_special(name, code, value):
    """The value a code stands for after the format's special codes (NaN, Inf) are applied."""
    exp_bits, man_bits, _ = FORMATS[name]
    exponent = (code >> man_bits) & ((1 << exp_bits) - 1)
    mantissa = code & ((1 << man_bits) - 1)
    top = (1 << exp_bits) - 1
    sign = -1.0 if (code >> (exp_bits + man_bits)) & 1 else 1.0
    if SPECIAL[name] == "fn" and exponent == top and mantissa == (1 << man_bits) - 1:
        return float("nan")
    if SPECIAL[name] == "ieee" and exponent == top:
        return sign * float("inf") if mantissa == 0 else float("nan")
    return value


def minifloat_values(name, decoder=decode):
    """All 2**bits codes of a format as float64, special codes applied. `decoder` lets a learner's decode be used."""
    exp_bits, man_bits, bias = FORMATS[name]
    codes = 1 << (1 + exp_bits + man_bits)
    return np.array([apply_special(name, c, decoder(c, exp_bits, man_bits, bias)) for c in range(codes)],
                    dtype=np.float64)


def e8m0_values():
    """The 256 scale codes of E8M0: 2 ** (code - 127), NaN at 255."""
    values = 2.0 ** (np.arange(256) - 127.0)
    values[255] = np.nan
    return values


def int4_values():
    return np.arange(-8, 8, dtype=np.float64)


def positive_half(name, values=None):
    """Finite values of the positive codes in code order (code 0 is zero): the grid the rounding works on."""
    all_values = minifloat_values(name) if values is None else np.asarray(values, dtype=np.float64)
    half = all_values[:len(all_values) // 2]
    return half[np.isfinite(half)]


def relative_step_at_top(name):
    """(largest - the one below it) / the one below it: how coarse the grid is at the top of its range."""
    half = positive_half(name)
    return float((half[-1] - half[-2]) / half[-2])


def nearest(x, grid):
    """Round to the nearest value of `grid` (ascending, non-negative, in code order), ties to the even code."""
    grid = np.asarray(grid, dtype=np.float64)
    a = np.abs(np.asarray(x, dtype=np.float64))
    index = np.clip(np.searchsorted(grid, a), 1, len(grid) - 1)
    low, high = grid[index - 1], grid[index]
    take_high = np.where(high - a == a - low, index % 2 == 0, high - a < a - low)
    return np.where(take_high, high, low)


def round_to(name, x, saturate=True, grid=None):
    """Round `x` to a float format. Saturating clamps to the largest finite value; non-saturating gives NaN
    (E4M3) or Inf (E5M2) above the range, as the `ml_dtypes` cast does (halfway past the top rounds up)."""
    half = positive_half(name) if grid is None else np.asarray(grid, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    a = np.abs(x)
    out = nearest(np.minimum(a, half[-1]), half)
    if not saturate and name != "e2m1":
        overflow = a >= half[-1] + (half[-1] - half[-2]) / 2
        out = np.where(overflow, np.inf if SPECIAL[name] == "ieee" else np.nan, out)
    result = np.copysign(out, x)
    return result if result.ndim else result[()]


# ---- scale rules ---------------------------------------------------------------------------------------------------

def mx_scale_exponent(block_amax, element_emax=2):
    """OCP MX v1.0: the shared exponent is floor(log2(largest magnitude)) minus the exponent of the largest element."""
    return np.floor(np.log2(np.asarray(block_amax, dtype=np.float64))) - element_emax


def mx_scale_exponent_roundup(block_amax, element_max=6.0):
    """The variant MLX uses: round the exponent up so that no value in the block clamps."""
    return np.ceil(np.log2(np.asarray(block_amax, dtype=np.float64) / element_max))


def nvfp4_scales(block_amax, tensor_amax):
    """NVIDIA's two-level rule: (s_enc, block scale before rounding to E4M3). s_enc = 6 * 448 / tensor_amax."""
    s_enc = np.float32(6 * 448) / np.float32(tensor_amax)
    return s_enc, np.asarray(block_amax, dtype=np.float32) / np.float32(6) * s_enc


_reference_mx_rule = mx_scale_exponent
_reference_nvfp4_rule = nvfp4_scales


# ---- block quantizers ----------------------------------------------------------------------------------------------

def _blocks(w, block):
    flat = np.asarray(w).reshape(-1)
    if flat.size % block:
        raise ValueError(f"{flat.size} values do not divide into blocks of {block}")
    return flat.reshape(-1, block)


def _int_blocks(w, block, bits):
    b = _blocks(np.asarray(w, dtype=np.float64), block)
    qmax = 2 ** (bits - 1) - 1
    scale = np.abs(b).max(axis=1, keepdims=True) / qmax
    return (np.clip(np.round(b / scale), -qmax - 1, qmax) * scale).reshape(np.shape(w))


def _float_blocks(w, block, name):
    b = _blocks(np.asarray(w, dtype=np.float64), block)
    scale = np.abs(b).max(axis=1, keepdims=True) / MAX_FINITE[name]
    return (round_to(name, b / scale, True) * scale).reshape(np.shape(w))


def _mx(w, name, element_emax, rule, block=32):
    b = _blocks(np.asarray(w, dtype=np.float64), block)
    amax = np.abs(b).max(axis=1, keepdims=True)
    amax = np.where(amax == 0, 1.0, amax)
    exponent = np.clip(np.asarray(rule(amax), dtype=np.float64), -127, 127)
    scale = 2.0 ** exponent
    return (round_to(name, b / scale, True) * scale).reshape(np.shape(w))


def _nvfp4(w, scales_rule, block=16):
    x = np.asarray(w, dtype=np.float32)
    b = _blocks(x, block)
    s_enc, scaled = scales_rule(np.abs(b).max(axis=1, keepdims=True), np.abs(x).max())
    s_enc = np.float32(s_enc)
    stored = round_to("e4m3", np.asarray(scaled, dtype=np.float64), True).astype(np.float32)
    s_dec = np.float32(1) / s_enc
    with np.errstate(divide="ignore"):
        s_enc_b = np.where(stored == 0, 0, np.float32(1) / (stored * s_dec)).astype(np.float32)
    q = round_to("e2m1", (b * s_enc_b).astype(np.float64), True)
    return (q * stored.astype(np.float64) * float(s_dec)).reshape(x.shape)


def quantize(w, label, mx_scale_exponent=None, nvfp4_scales=None):
    """Quantize `w` to the format named by `label` and dequantize: (array as float64, bits per value).

    `mx_scale_exponent` and `nvfp4_scales` replace the reference scale rules (a learner's functions)."""
    w = np.asarray(w)
    n = w.size
    mx_rule = mx_scale_exponent or _reference_mx_rule
    nv_rule = nvfp4_scales or _reference_nvfp4_rule
    if label == "int4":
        return nf4_ref.quantize_int4(w).astype(np.float64), 4 + 32 / 64
    if label == "nf4":
        return nf4_ref.quantize_nf4(w, nf4_ref.codebook()).astype(np.float64), 4 + 32 / 64
    if label == "fp4-e2m1":
        return _float_blocks(w, 64, "e2m1"), 4 + 32 / 64
    if label == "mxfp4":
        return _mx(w, "e2m1", 2, mx_rule), 4 + 8 / 32
    if label == "mxfp4-roundup":
        return _mx(w, "e2m1", 2, mx_scale_exponent_roundup), 4 + 8 / 32
    if label == "nvfp4":
        return _nvfp4(w, nv_rule), 4 + 8 / 16 + 32 / n
    if label == "int8":
        return _int_blocks(w, 64, 8), 8 + 32 / 64
    if label == "fp8-e4m3":
        return _float_blocks(w, 64, "e4m3"), 8 + 32 / 64
    if label == "fp8-e5m2":
        return _float_blocks(w, 64, "e5m2"), 8 + 32 / 64
    if label == "mxfp8":
        return _mx(w, "e4m3", 8, lambda amax: _reference_mx_rule(amax, 8)), 8 + 8 / 32
    if label == "int8-tensor":
        return _int_blocks(w, n, 8), 8 + 32 / n
    if label in ("fp8-e4m3-tensor", "fp8-e5m2-tensor"):
        return _float_blocks(w, n, label.split("-")[1]), 8 + 32 / n
    if label == "fp8-e4m3-noscale":
        return round_to("e4m3", np.asarray(w, dtype=np.float64), True).reshape(w.shape), 8
    raise ValueError(f"unknown format '{label}' (known: {', '.join(LABELS)})")


def block_of(label, n):
    """The slice text for a label: how many values share a scale."""
    return {"int4": "64", "nf4": "64", "fp4-e2m1": "64", "int8": "64", "fp8-e4m3": "64", "fp8-e5m2": "64",
            "mxfp4": "32", "mxfp4-roundup": "32", "mxfp8": "32", "nvfp4": "16", "int8-tensor": "tensor",
            "fp8-e4m3-tensor": "tensor", "fp8-e5m2-tensor": "tensor", "fp8-e4m3-noscale": "none"}[label]


def scale_type(label):
    return {"int4": "fp32 absmax / 7", "nf4": "fp32 absmax", "fp4-e2m1": "fp32 absmax / 6",
            "mxfp4": "E8M0, rounded down", "mxfp4-roundup": "E8M0, rounded up",
            "nvfp4": "E4M3 per block + fp32 per tensor", "int8": "fp32 absmax / 127",
            "fp8-e4m3": "fp32 absmax / 448", "fp8-e5m2": "fp32 absmax / 57344", "mxfp8": "E8M0",
            "int8-tensor": "one fp32 per tensor", "fp8-e4m3-tensor": "one fp32 per tensor",
            "fp8-e5m2-tensor": "one fp32 per tensor", "fp8-e4m3-noscale": "none (plain cast)"}[label]


# ---- decoding the stored bytes of a real checkpoint ----------------------------------------------------------------

def decode_packed_e2m1(packed, low_nibble_first=True, table=None):
    """Two E2M1 codes per byte -> values, shape [rows, 2 * columns]."""
    table = minifloat_values("e2m1") if table is None else np.asarray(table, dtype=np.float64)
    packed = np.asarray(packed, dtype=np.uint8)
    low, high = packed & 0x0F, packed >> 4
    pair = np.stack([low, high] if low_nibble_first else [high, low], axis=-1)
    return table[pair.reshape(packed.shape[0], packed.shape[1] * 2)]


def decode_nvfp4(packed, block_scale_bytes, global_scale, e2m1=None, e4m3=None):
    """value x E4M3 block scale / fp32 global scale, blocks of 16 along each row."""
    values = decode_packed_e2m1(packed, table=e2m1)
    e4 = minifloat_values("e4m3") if e4m3 is None else np.asarray(e4m3, dtype=np.float64)
    scales = e4[np.asarray(block_scale_bytes, dtype=np.uint8)]
    rows, cols = values.shape
    return (values.reshape(rows, cols // 16, 16) * scales[..., None] / float(np.asarray(global_scale).reshape(-1)[0])
            ).reshape(rows, cols)


def decode_mxfp4(packed, scale_codes, e2m1=None):
    """value x 2 ** (code - 127), blocks of 32 along each row."""
    values = decode_packed_e2m1(packed, table=e2m1)
    scales = 2.0 ** (np.asarray(scale_codes, dtype=np.int64) - 127.0)
    rows, cols = values.shape
    return (values.reshape(rows, cols // 32, 32) * scales[..., None]).reshape(rows, cols)
