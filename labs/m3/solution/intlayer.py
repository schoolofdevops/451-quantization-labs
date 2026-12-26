"""A linear layer on integer codes: exact integer sums, then one multiplication to rescale."""

import numpy as np


def accumulate(q_x, q_w, bias_q, x_zp, w_zp):
    """Offset subtraction, then an integer dot product plus the bias, all in INT32."""
    x = np.asarray(q_x).astype(np.int32) - x_zp
    w = np.asarray(q_w).astype(np.int32) - w_zp
    return x @ w.T + bias_q


def int_linear(q_x, q_w, bias_q, x_zp, w_zp, out_scale, out_zp):
    """Output codes as INT8: the sum times out_scale, plus the output zero point, clamped."""
    acc = accumulate(q_x, q_w, bias_q, x_zp, w_zp)
    q = np.round(acc * out_scale) + out_zp
    return np.clip(q, -128, 127).astype(np.int8)


def pack_int4(values):
    """Signed 4-bit codes, two to a byte, the first of each pair in the low half."""
    v = np.asarray(values).astype(np.int8).astype(np.uint8) & 0x0F     # keep the low four bits
    if v.size % 2:
        v = np.append(v, np.uint8(0))                                  # odd count: pad the last byte
    pairs = v.reshape(-1, 2)
    return (pairs[:, 0] | (pairs[:, 1] << 4)).astype(np.uint8).tobytes()


def unpack_int4(data, count):
    """The first `count` codes stored in `data`."""
    b = np.frombuffer(data, dtype=np.uint8)
    halves = np.stack([b & 0x0F, b >> 4], axis=1).reshape(-1)
    codes = halves[:count].astype(np.int8)
    return np.where(codes > 7, codes - 16, codes).astype(np.int8)     # 8 to 15 stand for -8 to -1
