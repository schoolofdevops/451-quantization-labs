"""The NF4 codebook: 16 values at the quantiles of a normal distribution, scaled to run from -1 to 1, with an exact zero.

Write the body of `codebook`. The recipe, from the QLoRA paper:
  1. take the normal quantiles at the probabilities linspace(offset, 0.5, 9)[:-1] for the 8 positive values
  2. and at linspace(offset, 0.5, 8)[:-1] for the 7 negative values (negate them)
  3. add one exact zero, sort the 16 values
  4. divide by the largest magnitude, so the values run from -1 to 1
`offset` is the number bitsandbytes uses by default.
"""

from statistics import NormalDist

import numpy as np


def codebook(offset=0.9677083):
    normal = NormalDist()                      # normal.inv_cdf(p) is the quantile of the standard normal at p
    raise NotImplementedError("write codebook")
