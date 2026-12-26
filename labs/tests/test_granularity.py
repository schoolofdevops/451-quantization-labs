import json
from pathlib import Path

import numpy as np
import pytest

from quantkit.ref import quantize_groups, quantize_tokens, sweep_granularity

LABS = Path(__file__).resolve().parents[1]
KEYS = ["granularity", "group_size", "payload_bytes", "metadata_bytes", "weight_mse", "output_mse"]


@pytest.fixture(scope="module")
def shared():
    """The shared tensor with one large channel: row 2 of W is ten times larger."""
    arrays = np.load(LABS / "shared" / "data" / "shared-tensor.npz")
    w = arrays["W"].copy()
    w[2] *= 10
    return {"w": w, "x": arrays["X"], "unusual": np.roll(arrays["X"], 1, axis=1)}


# ---------- quantize_groups ----------

def test_one_scale_for_the_tensor_leaves_the_small_channel_at_zero(shared):
    rebuilt, scales = quantize_groups(shared["w"], 4, shared["w"].size)
    assert scales == 1
    assert not rebuilt[1].any()
    assert np.allclose(rebuilt[2], np.array([-7, 1, 4, 3, -1, -3, -1, 3]) * (5.4 / 7), atol=1e-6)


def test_one_scale_per_output_channel_gives_row_0_its_module_2_codes(shared):
    rebuilt, scales = quantize_groups(shared["w"], 4, 8)
    assert scales == 4
    assert np.allclose(rebuilt[0], np.array([2, -1, 0, 7, 0, 1, -2, 0]) * 0.27, atol=1e-6)
    assert np.allclose(rebuilt[1], np.array([2, -4, 1, 1, -2, -2, 2, -7]) * (0.1 / 7), atol=1e-6)


def test_groups_inside_a_row_each_get_their_own_scale(shared):
    rebuilt, scales = quantize_groups(shared["w"], 4, 4)
    assert scales == 8
    # the second half of row 0 is -0.08 0.27 -0.52 0.12, so its scale is 0.52 / 7
    assert np.allclose(rebuilt[0, 4:], np.array([-1, 4, -7, 2]) * (0.52 / 7), atol=1e-6)


def test_a_scale_for_every_weight_rebuilds_the_weights(shared):
    rebuilt, scales = quantize_groups(shared["w"], 4, 1)
    assert scales == 32
    assert np.allclose(rebuilt, shared["w"], atol=1e-6)


def test_the_result_is_float32_with_the_shape_of_the_weights(shared):
    rebuilt, scales = quantize_groups(shared["w"], 8, 2)
    assert rebuilt.dtype == np.float32 and rebuilt.shape == (4, 8)
    assert isinstance(scales, int)


def test_a_group_that_is_all_zeros_stays_zero():
    w = np.array([[0.0, 0.0, 0.5, -0.25]], dtype=np.float32)
    rebuilt, scales = quantize_groups(w, 4, 2)
    assert scales == 2
    assert np.isfinite(rebuilt).all() and rebuilt[0, :2].tolist() == [0.0, 0.0]


def test_the_weights_are_not_changed_in_place(shared):
    before = shared["w"].copy()
    quantize_groups(shared["w"], 4, 4)
    assert np.array_equal(shared["w"], before)


@pytest.mark.parametrize("group_size", [3, 16, 0, 64])
def test_a_group_size_must_divide_a_row_or_cover_the_tensor(shared, group_size):
    with pytest.raises(ValueError, match="group size"):
        quantize_groups(shared["w"], 4, group_size)


@pytest.mark.parametrize("bits", [1, 9])
def test_bits_outside_2_to_8_are_refused(shared, bits):
    with pytest.raises(ValueError, match="bits"):
        quantize_groups(shared["w"], bits, 8)


# ---------- sweep_granularity ----------

def test_a_sweep_has_one_row_per_group_size_with_the_six_keys(shared):
    rows = sweep_granularity(shared["w"], shared["x"], 4, [32, 8, 4, 2, 1])
    assert [list(row) for row in rows] == [KEYS] * 5
    assert [row["group_size"] for row in rows] == [32, 8, 4, 2, 1]
    assert [row["granularity"] for row in rows] == ["per-tensor", "per-channel", "per-group", "per-group",
                                                    "per-group"]


def test_storage_counts_the_codes_and_one_fp32_scale_per_group(shared):
    rows = sweep_granularity(shared["w"], shared["x"], 4, [32, 8, 4, 2, 1])
    assert [row["payload_bytes"] for row in rows] == [16] * 5
    assert [row["metadata_bytes"] for row in rows] == [4, 16, 32, 64, 128]


def test_weight_error_falls_as_groups_get_smaller(shared):
    rows = sweep_granularity(shared["w"], shared["x"], 4, [32, 8, 4, 2, 1])
    assert [round(row["weight_mse"], 5) for row in rows] == [0.03689, 0.0111, 0.00575, 0.00216, 0.0]


def test_output_error_on_the_shared_batch(shared):
    rows = sweep_granularity(shared["w"], shared["x"], 4, [32, 8, 4, 2, 1])
    assert [round(row["output_mse"], 5) for row in rows] == [0.31158, 0.17051, 0.02897, 0.02833, 0.0]


def test_on_other_inputs_the_smallest_weight_error_is_not_the_smallest_output_error(shared):
    rows = sweep_granularity(shared["w"], shared["unusual"], 4, [32, 8, 4, 2])
    assert [round(row["output_mse"], 5) for row in rows] == [0.30838, 0.02343, 0.07344, 0.03716]
    per_channel, groups_of_4 = rows[1], rows[2]
    assert groups_of_4["weight_mse"] < per_channel["weight_mse"]
    assert groups_of_4["output_mse"] > per_channel["output_mse"]


def test_the_payload_is_rounded_up_to_whole_bytes(shared):
    assert sweep_granularity(shared["w"], shared["x"], 3, [8])[0]["payload_bytes"] == 12
    five = np.array([[0.1, -0.2, 0.3, 0.4, -0.5]], dtype=np.float32)
    assert sweep_granularity(five, np.ones((2, 5), dtype=np.float32), 3, [5])[0]["payload_bytes"] == 2


def test_a_scale_can_be_counted_at_another_width(shared):
    rows = sweep_granularity(shared["w"], shared["x"], 4, [8, 4], scale_bytes=2)
    assert [row["metadata_bytes"] for row in rows] == [8, 16]


def test_a_matrix_with_one_row_is_per_tensor_when_one_scale_covers_it():
    w = np.array([[0.5, -0.25, 0.125, 1.0]], dtype=np.float32)
    rows = sweep_granularity(w, np.ones((1, 4), dtype=np.float32), 8, [4, 2])
    assert [row["granularity"] for row in rows] == ["per-tensor", "per-group"]


def test_rows_can_be_written_as_json(shared):
    rows = sweep_granularity(shared["w"], shared["x"], 4, [32, 8])
    assert json.loads(json.dumps(rows)) == rows
    assert all(type(row["weight_mse"]) is float and type(row["payload_bytes"]) is int for row in rows)


def test_a_sweep_refuses_a_group_size_that_does_not_fit(shared):
    with pytest.raises(ValueError, match="group size"):
        sweep_granularity(shared["w"], shared["x"], 4, [8, 3])


# ---------- quantize_tokens ----------

def test_one_scale_for_the_batch_or_one_per_token(shared):
    whole, one = quantize_tokens(shared["x"], 8, per_token=False)
    rows, sixteen = quantize_tokens(shared["x"], 8, per_token=True)
    assert (one, sixteen) == (1, 16)
    assert whole.shape == rows.shape == (16, 8) and rows.dtype == np.float32


def test_a_loud_token_no_longer_sets_the_scale_of_the_others(shared):
    x = shared["x"].copy()
    x[5] *= 20
    whole, _ = quantize_tokens(x, 8, per_token=False)
    rows, _ = quantize_tokens(x, 8, per_token=True)
    quiet = [i for i in range(16) if i != 5]
    assert np.mean((x[quiet] - rows[quiet]) ** 2) < np.mean((x[quiet] - whole[quiet]) ** 2) / 100
    assert np.allclose(whole[5], rows[5], atol=1e-6)        # the loud token has the same scale either way
