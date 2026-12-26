"""Pack signed 4-bit codes two to a byte, and unpack them again."""

import numpy as np

from intlayer import pack_int4, unpack_int4
from quantkit.ref import choose_qparams, quantize

row = np.load("shared/data/shared-tensor.npz")["W"][0]
codes = quantize(row, *choose_qparams(row, bits=4, scheme="symmetric"))

for label, values in (("eight codes", codes), ("five codes", codes[:5])):
    print(f"{label}  {values}")
    packed = pack_int4(values)
    print(f"  packed    {packed.hex(' ')}   {len(packed)} bytes")
    print(f"  unpacked  {unpack_int4(packed, len(values))}")
