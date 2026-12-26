"""A linear layer on integer codes, and signed 4-bit codes packed two to a byte.

    sum    = (input codes - input zero point) . (weight codes - weight zero point) + bias      INT32, exact
    output = clamp(round(sum * out_scale) + output zero point, -128, 127)                      INT8

`out_scale` is the one number that takes a sum to output codes: input scale * weight scale / output scale.
The bias is stored in the units of the sum: round(bias / (input scale * weight scale)).

These are the reference versions of the functions written in module 3. Later labs import them from here.
"""

import numpy as np


def accumulate(q_x, q_w, bias_q, x_zp, w_zp):
    """Offset subtraction, then an integer dot product plus the bias, all in INT32.

    q_x is [inputs] or [batch, inputs]; q_w is [inputs] or [outputs, inputs]. Like the hardware it
    stands for, an INT32 sum that grows past 2,147,483,647 wraps.
    """
    x = np.asarray(q_x).astype(np.int32) - np.int32(x_zp)
    w = np.asarray(q_w).astype(np.int32) - np.int32(w_zp)
    return (x @ w.T + np.asarray(bias_q, dtype=np.int32)).astype(np.int32)


def int_linear(q_x, q_w, bias_q, x_zp, w_zp, out_scale, out_zp):
    """Output codes as INT8: the sum times out_scale, plus the output zero point, clamped to -128..127.

    Rounding is half to even.
    """
    acc = accumulate(q_x, q_w, bias_q, x_zp, w_zp)
    q = np.round(acc * out_scale) + out_zp
    return np.clip(q, -128, 127).astype(np.int8)


def pack_int4(values):
    """Signed 4-bit codes (-8 to 7), two to a byte, the first of each pair in the low half.

    An odd number of codes leaves the high half of the last byte at 0.
    """
    v = np.asarray(values).reshape(-1)
    if v.size and (v.min() < -8 or v.max() > 7):
        raise ValueError(f"a signed 4-bit code is -8 to 7, got values from {v.min()} to {v.max()}")
    v = v.astype(np.int8).astype(np.uint8) & 0x0F      # keep the low four bits: -1 is stored as 15
    if v.size % 2:
        v = np.append(v, np.uint8(0))
    pairs = v.reshape(-1, 2)
    return (pairs[:, 0] | (pairs[:, 1] << 4)).astype(np.uint8).tobytes()


def unpack_int4(data, count):
    """The first `count` codes stored in `data`, as INT8. The stored values 8 to 15 stand for -8 to -1."""
    b = np.frombuffer(data, dtype=np.uint8)
    if count > 2 * b.size:
        raise ValueError(f"{b.size} bytes hold {2 * b.size} codes, {count} were asked for")
    halves = np.stack([b & 0x0F, b >> 4], axis=1).reshape(-1)[:count].astype(np.int8)
    return np.where(halves > 7, halves - 16, halves).astype(np.int8)
