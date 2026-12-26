"""Compare a learner's file with the reference, case by case.

Three kinds of file can be checked: the quantizer of module 2 ("affine"), the integer layer of
module 3 ("integer") and the grouping functions of module 4 ("granularity"). The kind is told from the
functions the file holds.
"""

import importlib.util
import math
import warnings
from pathlib import Path

import numpy as np

from quantkit.pins import KitError
from quantkit.ref import affine, granularity, integer

KINDS = {
    "affine": ["choose_qparams", "quantize", "dequantize", "error_report"],
    "integer": ["accumulate", "int_linear", "pack_int4", "unpack_int4"],
    "granularity": ["quantize_groups", "sweep_granularity"],
}
FUNCTIONS = KINDS["affine"]


def load_module(path):
    """Import the Python file at `path` and return it as a module."""
    path = Path(path)
    if not path.is_file():
        raise KitError(f"file not found: {path}")
    spec = importlib.util.spec_from_file_location(f"learner_{path.stem}", path)
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as e:  # a syntax error or a failing import in the learner's file
        raise KitError(f"{path} could not be loaded: {type(e).__name__}: {e}")
    return module


def _require(module, kind, path):
    missing = [name for name in KINDS[kind] if not callable(getattr(module, name, None))]
    if missing:
        raise KitError(f"{path} has no function named {', '.join(missing)}")
    return module


def load_implementation(path, kind="affine"):
    """Import the file at `path` and return it, with every function of `kind` present."""
    return _require(load_module(path), kind, path)


def kinds_in(module):
    """Which kinds of function the module defines, complete or not. A function it only imports does not count."""
    def defined(name):
        function = getattr(module, name, None)
        return callable(function) and getattr(function, "__module__", None) == module.__name__
    found = [kind for kind, names in KINDS.items() if any(defined(n) for n in names)]
    if not found:
        every = " or ".join(", ".join(names) for names in KINDS.values())
        raise KitError(f"the file holds none of the functions this command checks ({every})")
    return found


def cases(labs_root):
    """The tensors and settings every implementation is tried on."""
    shared = np.load(Path(labs_root) / "shared" / "data" / "shared-tensor.npz")
    w, x = shared["W"], shared["X"]
    zeros = np.zeros(8, dtype=np.float32)
    above_zero = np.array([0.5, 1.0, 2.0], dtype=np.float32)
    return [
        ("row 0 of W, symmetric, 8 bits", w[0], {"bits": 8, "scheme": "symmetric"}),
        ("row 0 of W, symmetric, 4 bits", w[0], {"bits": 4, "scheme": "symmetric"}),
        ("row 0 of W, range clipped to -0.52..0.52, 4 bits", w[0],
         {"bits": 4, "scheme": "symmetric", "clip": (-0.52, 0.52)}),
        ("W, asymmetric, 8 bits", w, {"bits": 8, "scheme": "asymmetric"}),
        ("X, asymmetric, 8 bits", x, {"bits": 8, "scheme": "asymmetric"}),
        ("X, symmetric, 8 bits", x, {"bits": 8, "scheme": "symmetric"}),
        ("X, asymmetric, unsigned 8 bits", x, {"bits": 8, "scheme": "asymmetric", "signed": False}),
        ("values all above zero, asymmetric", above_zero, {"bits": 8, "scheme": "asymmetric"}),
        ("all-zero tensor, asymmetric", zeros, {"bits": 8, "scheme": "asymmetric"}),
        ("all-zero tensor, symmetric", zeros, {"bits": 8, "scheme": "symmetric"}),
    ]


def _same(a, b):
    if math.isinf(a) or math.isinf(b):
        return a == b
    return math.isclose(a, b, rel_tol=1e-5, abs_tol=1e-7)


def _compare(impl, x, settings):
    """Return None when `impl` agrees with the reference on this case, or one sentence saying how it differs."""
    want = affine.choose_qparams(x, **settings)
    got = impl.choose_qparams(x.copy(), **settings)
    if len(got) != 4:
        return f"choose_qparams returned {len(got)} values, the reference returns 4"
    for name, g, w in zip(("scale", "zero point", "qmin", "qmax"), got, want):
        if not _same(float(g), float(w)):
            return f"{name} is {g}, the reference gives {w}"
    want_codes = affine.quantize(x, *want)
    got_codes = np.asarray(impl.quantize(x.copy(), *want))
    if got_codes.shape != want_codes.shape:
        return f"quantize returned {got_codes.shape} codes, the reference returns {want_codes.shape}"
    differing = int((got_codes.astype(np.int64) != want_codes.astype(np.int64)).sum())
    if differing:
        return f"{differing} of {want_codes.size} codes differ from the reference"
    want_back = affine.dequantize(want_codes, want[0], want[1])
    got_back = np.asarray(impl.dequantize(want_codes.copy(), want[0], want[1]), dtype=np.float64)
    if got_back.shape != want_back.shape or not np.allclose(got_back, want_back, atol=1e-5):
        return "dequantize returns different values from the reference"
    want_report = affine.error_report(x, *want)
    got_report = impl.error_report(x.copy(), *want)
    if set(got_report) != set(want_report):
        return f"error_report has keys {sorted(got_report)}, the reference has {sorted(want_report)}"
    for key, w in want_report.items():
        if not _same(float(got_report[key]), float(w)):
            return f"error_report {key} is {got_report[key]}, the reference gives {w}"
    return None


def _short(values):
    values = np.asarray(values).reshape(-1).tolist()
    return str(values[0]) if len(values) == 1 else str(values)


def _same_integers(got, want, what):
    """None when the two integer results are equal, or one sentence saying how they differ."""
    got, want = np.asarray(got), np.asarray(want)
    if got.shape != want.shape:
        return f"returned shape {got.shape}, the reference returns {want.shape}"
    differing = int((got.astype(np.int64) != want.astype(np.int64)).sum())
    if not differing:
        return None
    if want.size <= 8:
        return f"gives {_short(got)}, the reference gives {_short(want)}"
    return f"{differing} of {want.size} {what} differ from the reference"


def integer_cases(labs_root):
    """[(case name, function of the implementation that returns a problem or None)]."""
    shared = np.load(Path(labs_root) / "shared" / "data" / "shared-tensor.npz")
    w, x = shared["W"], shared["X"]
    x_scale, x_zp, *x_range = affine.choose_qparams(x, bits=8, scheme="asymmetric")
    w_scale, w_zp, *w_range = affine.choose_qparams(w, bits=8, scheme="symmetric")
    q_x, q_w = affine.quantize(x, x_scale, x_zp, *x_range), affine.quantize(w, w_scale, w_zp, *w_range)
    unit = x_scale * w_scale
    bias_q = np.round(np.array([0.50, -0.25, 0.10, -0.40]) / unit).astype(np.int32)
    y_scale, y_zp, _, _ = affine.choose_qparams(x @ w.T, bits=8, scheme="asymmetric")
    rng = np.random.default_rng(451)
    u_x = rng.integers(0, 256, size=(3, 8)).astype(np.uint8)
    wide_x, wide_w = np.full((1, 64), 127, dtype=np.int8), np.full((1, 64), 127, dtype=np.int8)
    eight, five = np.array([2, -1, 0, 7, 0, 1, -2, 0], dtype=np.int8), np.array([2, -1, 0, 7, 0], dtype=np.int8)
    sixteen = np.arange(-8, 8, dtype=np.int8)

    def sums(*args):
        return lambda impl: _same_integers(impl.accumulate(*args), integer.accumulate(*args), "sums")

    def layer(*args):
        return lambda impl: _same_integers(impl.int_linear(*args), integer.int_linear(*args), "output codes")

    def packed(values):
        def check(impl):
            got, want = bytes(impl.pack_int4(values.copy())), integer.pack_int4(values)
            return None if got == want else f"packs to {got.hex(' ')}, the reference gives {want.hex(' ')}"
        return check

    def unpacked(values):
        data = integer.pack_int4(values)
        return lambda impl: _same_integers(impl.unpack_int4(data, values.size),
                                           integer.unpack_int4(data, values.size), "codes")

    return [
        ("accumulate: input 0 against row 0 of W", sums(q_x[0], q_w[0], 0, x_zp, w_zp)),
        ("accumulate: 16 inputs and 4 outputs, with a bias", sums(q_x, q_w, bias_q, x_zp, w_zp)),
        ("accumulate: UINT8 input codes, zero point 194", sums(u_x, q_w, 0, 194, w_zp)),
        ("accumulate: weight zero point 5", sums(np.clip(q_x, -128, -1), q_w, bias_q, x_zp, 5)),
        ("accumulate: sums that need more than 16 bits", sums(wide_x, wide_w, 0, -128, 0)),
        ("int_linear: 16 inputs and 4 outputs", layer(q_x, q_w, bias_q, x_zp, w_zp, unit / y_scale, y_zp)),
        ("int_linear: outputs that saturate", layer(q_x, q_w, bias_q, x_zp, w_zp, 40 * unit / y_scale, y_zp)),
        ("pack_int4: eight codes", packed(eight)),
        ("pack_int4: five codes", packed(five)),
        ("unpack_int4: all sixteen values", unpacked(sixteen)),
        ("unpack_int4: five codes from three bytes", unpacked(five)),
    ]


def granularity_cases(labs_root):
    """[(case name, function of the implementation that returns a problem or None)]."""
    shared = np.load(Path(labs_root) / "shared" / "data" / "shared-tensor.npz")
    w, x = shared["W"].copy(), shared["X"]
    w[2] *= 10                                                   # one large channel
    other = np.roll(x, 1, axis=1)
    with_zeros = np.array([[0.0, 0.0, 0.5, -0.25], [0.3, -0.6, 0.0, 0.0]], dtype=np.float32)

    def groups(weights, bits, group_size):
        def check(impl):
            want, want_count = granularity.quantize_groups(weights, bits, group_size)
            got = impl.quantize_groups(weights.copy(), bits, group_size)
            if not isinstance(got, tuple) or len(got) != 2:
                return "must return two things: the rebuilt weights and the number of scales"
            got, got_count = np.asarray(got[0], dtype=np.float64), got[1]
            if int(got_count) != want_count:
                return f"makes {int(got_count)} scales, the reference makes {want_count}"
            if got.shape != want.shape:
                return f"returned shape {got.shape}, the reference returns {want.shape}"
            differing = int((~np.isclose(got, want, atol=1e-6)).sum())
            return f"{differing} of {want.size} rebuilt weights differ from the reference" if differing else None
        return check

    def sweep(weights, inputs, bits, group_sizes):
        def check(impl):
            want = granularity.sweep_granularity(weights, inputs, bits, group_sizes)
            got = impl.sweep_granularity(weights.copy(), inputs.copy(), bits, list(group_sizes))
            if len(got) != len(want):
                return f"returned {len(got)} rows, the reference returns {len(want)}"
            for g, w_row in zip(got, want):
                where = f"row for group size {w_row['group_size']}"
                if set(g) != set(w_row):
                    return f"{where} has keys {sorted(g)}, the reference has {sorted(w_row)}"
                for key, value in w_row.items():
                    same = g[key] == value if isinstance(value, (str, int)) else _same(float(g[key]), value)
                    if not same:
                        return f"{where}: {key} is {g[key]}, the reference gives {value}"
            return None
        return check

    return [
        ("quantize_groups: one scale for the tensor", groups(w, 4, w.size)),
        ("quantize_groups: one scale per output channel", groups(w, 4, 8)),
        ("quantize_groups: groups of 4", groups(w, 4, 4)),
        ("quantize_groups: groups of 2 at 3 bits", groups(w, 3, 2)),
        ("quantize_groups: a group that is all zeros", groups(with_zeros, 4, 2)),
        ("sweep_granularity: five group sizes at 4 bits", sweep(w, x, 4, [32, 8, 4, 2, 1])),
        ("sweep_granularity: the same sweep on other inputs", sweep(w, other, 4, [32, 8, 4, 2, 1])),
        ("sweep_granularity: 8 bits", sweep(w, x, 8, [32, 8, 4])),
        ("sweep_granularity: 3 bits, payload rounded up to whole bytes", sweep(w[:, :5], x[:, :5], 3, [20, 5, 1])),
    ]


def verify(impl, labs_root, kind="affine"):
    """Return [(case name, problem or None)] for every case of `kind`."""
    if kind == "integer":
        checks = integer_cases(labs_root)
    elif kind == "granularity":
        checks = granularity_cases(labs_root)
    else:
        checks = [(name, lambda impl, x=x, settings=settings: _compare(impl, x, settings))
                  for name, x, settings in cases(labs_root)]
    results = []
    for name, check in checks:
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            try:
                problem = check(impl)
            except Exception as e:  # the learner's code raised on this case
                problem = f"{type(e).__name__}: {e}"
        results.append((name, problem))
    return results
