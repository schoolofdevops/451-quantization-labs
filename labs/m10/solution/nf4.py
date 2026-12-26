"""The NF4 codebook: 16 values at the quantiles of a normal distribution, scaled to run from -1 to 1, with an exact zero."""

from statistics import NormalDist

import numpy as np


def codebook(offset=0.9677083):
    normal = NormalDist()
    positive = [normal.inv_cdf(p) for p in np.linspace(offset, 0.5, 9)[:-1]]       # 8 positive quantiles
    negative = [-normal.inv_cdf(p) for p in np.linspace(offset, 0.5, 8)[:-1]]      # 7 negative quantiles
    values = np.array(sorted(positive + negative + [0.0]))                         # plus one exact zero
    return values / np.abs(values).max()                                           # scale to -1 .. 1
