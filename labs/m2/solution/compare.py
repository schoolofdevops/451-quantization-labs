"""Compare the two schemes on signed weights and on one-sided activations."""

import numpy as np

from affine import choose_qparams, error_report

shared = np.load("shared/data/shared-tensor.npz")
tensors = {
    "weights W": shared["W"],
    "activations X": shared["X"],
    "all zeros": np.zeros(8, dtype=np.float32),
}

for name, x in tensors.items():
    print(f"{name}: min {x.min():.2f}  max {x.max():.2f}")
    for scheme in ("asymmetric", "symmetric"):
        scale, zero_point, qmin, qmax = choose_qparams(x, bits=8, scheme=scheme)
        report = error_report(x, scale, zero_point, qmin, qmax)
        print(f"  {scheme:<10}  scale {scale:.6f}  zero point {zero_point:>4}  "
              f"rounding_error_max {report['rounding_error_max']:.6f}  "
              f"clipped_count {report['clipped_count']}  sqnr_db {report['sqnr_db']:.2f}")
