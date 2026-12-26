"""The shared tensor is drawn in every deck and reused in M2, M3, M4 and M9, so its values are locked."""

import importlib.util
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "shared" / "data"


def _generator():
    spec = importlib.util.spec_from_file_location("make_shared_tensor", DATA / "make_shared_tensor.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_committed_file_is_what_the_generator_makes():
    stored = np.load(DATA / "shared-tensor.npz")
    made = _generator().make()
    assert set(stored.files) == {"W", "X"}
    np.testing.assert_array_equal(stored["W"], made["W"])
    np.testing.assert_array_equal(stored["X"], made["X"])


def test_shapes_and_types():
    t = np.load(DATA / "shared-tensor.npz")
    assert t["W"].shape == (4, 8) and t["W"].dtype == np.float32   # [out_features, in_features]
    assert t["X"].shape == (16, 8) and t["X"].dtype == np.float32  # a batch of 16 inputs


def test_row_0_is_the_row_quantized_by_hand():
    w = np.load(DATA / "shared-tensor.npz")["W"]
    np.testing.assert_array_equal(
        w[0], np.array([0.42, -0.31, 0.05, 1.89, -0.08, 0.27, -0.52, 0.12], dtype=np.float32))
    assert float(np.abs(w).max()) == float(np.float32(1.89))  # the outlier in row 0 sets the range of the matrix


def test_the_input_batch_is_one_sided_with_exact_zeros():
    x = np.load(DATA / "shared-tensor.npz")["X"]
    assert float(x.min()) == 0.0
    assert int((x == 0).sum()) == 40
    assert float(x.max()) == float(np.float32(3.28))


def test_every_value_has_two_decimals_so_slides_can_print_it():
    t = np.load(DATA / "shared-tensor.npz")
    for key in ("W", "X"):
        np.testing.assert_array_equal(t[key], np.round(t[key].astype(np.float64), 2).astype(np.float32))
