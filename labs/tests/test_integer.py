from pathlib import Path

import numpy as np
import pytest

from quantkit.ref import (accumulate, choose_qparams, dequantize, int_linear, pack_int4, quantize,
                          unpack_int4)

LABS = Path(__file__).resolve().parents[1]
BIAS = np.array([0.50, -0.25, 0.10, -0.40], dtype=np.float32)


@pytest.fixture(scope="module")
def layer():
    """The shared tensor as codes: inputs asymmetric, weights symmetric, both at 8 bits."""
    shared = np.load(LABS / "shared" / "data" / "shared-tensor.npz")
    w, x = shared["W"], shared["X"]
    x_scale, x_zp, *x_range = choose_qparams(x, bits=8, scheme="asymmetric")
    w_scale, w_zp, *w_range = choose_qparams(w, bits=8, scheme="symmetric")
    return {"w": w, "x": x, "x_scale": x_scale, "x_zp": x_zp, "w_scale": w_scale, "w_zp": w_zp,
            "q_x": quantize(x, x_scale, x_zp, *x_range), "q_w": quantize(w, w_scale, w_zp, *w_range)}


def test_one_input_against_one_row_gives_the_sum_worked_out_by_hand(layer):
    acc = accumulate(layer["q_x"][0], layer["q_w"][0], 0, layer["x_zp"], layer["w_zp"])
    assert int(acc) == 616 - 756 + 2032 + 4266 - 2415 == 3743


def test_the_accumulator_is_int32(layer):
    assert accumulate(layer["q_x"], layer["q_w"], 0, layer["x_zp"], layer["w_zp"]).dtype == np.int32


def test_a_batch_gives_one_sum_per_input_and_output(layer):
    acc = accumulate(layer["q_x"], layer["q_w"], 0, layer["x_zp"], layer["w_zp"])
    assert acc.shape == (16, 4)
    assert int(acc.min()) == -7329 and int(acc.max()) == 11789


def test_int8_codes_do_not_wrap_when_the_zero_point_is_subtracted():
    acc = accumulate(np.array([127, 127], dtype=np.int8), np.array([[127, 127]], dtype=np.int8), 0, -128, 0)
    assert acc.tolist() == [2 * 255 * 127]


def test_uint8_codes_do_not_wrap_either():
    acc = accumulate(np.array([191, 255], dtype=np.uint8), np.array([[2, 3]], dtype=np.int8), 0, 194, 0)
    assert acc.tolist() == [-3 * 2 + 61 * 3]


def test_a_zero_point_that_is_a_numpy_uint8_is_accepted():
    acc = accumulate(np.array([191], dtype=np.uint8), np.array([[2]], dtype=np.int8), 0, np.uint8(194), np.int8(0))
    assert acc.tolist() == [-6]


def test_the_weight_zero_point_is_subtracted_too():
    acc = accumulate(np.array([10], dtype=np.int8), np.array([[5]], dtype=np.int8), 0, 0, -3)
    assert acc.tolist() == [80]


def test_the_bias_is_added_in_accumulator_units(layer):
    bias_q = np.round(BIAS / (layer["x_scale"] * layer["w_scale"])).astype(np.int32)
    assert bias_q.tolist() == [2612, -1306, 522, -2090]
    acc = accumulate(layer["q_x"][0], layer["q_w"], bias_q, layer["x_zp"], layer["w_zp"])
    assert int(acc[0]) == 3743 + 2612


def test_the_integer_layer_equals_float_arithmetic_on_the_reconstructed_values(layer):
    y = layer["x"] @ layer["w"].T + BIAS
    y_scale, y_zp, *y_range = choose_qparams(y, bits=8, scheme="asymmetric")
    acc_unit = layer["x_scale"] * layer["w_scale"]
    bias_q = np.round(BIAS / acc_unit).astype(np.int32)
    codes = int_linear(layer["q_x"], layer["q_w"], bias_q, layer["x_zp"], layer["w_zp"], acc_unit / y_scale, y_zp)
    rebuilt = (dequantize(layer["q_x"], layer["x_scale"], layer["x_zp"])
               @ dequantize(layer["q_w"], layer["w_scale"], layer["w_zp"]).T + BIAS)
    assert codes.dtype == np.int8 and codes.shape == (16, 4)
    assert (codes == quantize(rebuilt, y_scale, y_zp, *y_range)).all()
    assert int(codes[0, 0]) == 54


def test_output_codes_saturate_at_both_ends():
    q_x = np.array([[100], [-100]], dtype=np.int8)
    codes = int_linear(q_x, np.array([[100]], dtype=np.int8), 0, 0, 0, 1.0, 0)
    assert codes.tolist() == [[127], [-128]]


def test_output_rounding_is_half_to_even():
    q_x = np.array([[1], [3]], dtype=np.int8)
    assert int_linear(q_x, np.array([[1]], dtype=np.int8), 0, 0, 0, 0.5, 0).tolist() == [[0], [2]]


def test_eight_codes_pack_into_four_bytes_low_half_first():
    packed = pack_int4([2, -1, 0, 7, 0, 1, -2, 0])
    assert isinstance(packed, bytes)
    assert packed == bytes.fromhex("f2 70 10 0e")


def test_an_odd_count_is_padded_with_zero():
    assert pack_int4([2, -1, 0, 7, 0]) == bytes.fromhex("f2 70 00")


def test_the_extremes_pack():
    assert pack_int4([-8, 7, -1]) == bytes.fromhex("78 0f")


def test_nothing_packs_to_nothing():
    assert pack_int4([]) == b""
    assert unpack_int4(b"", 0).tolist() == []


def test_a_value_that_does_not_fit_in_four_bits_is_refused():
    with pytest.raises(ValueError, match="-8 to 7"):
        pack_int4([0, 8])
    with pytest.raises(ValueError, match="-8 to 7"):
        pack_int4([-9])


def test_all_sixteen_values_survive_the_round_trip():
    values = np.arange(-8, 8, dtype=np.int8)
    back = unpack_int4(pack_int4(values), 16)
    assert back.dtype == np.int8
    assert back.tolist() == values.tolist()


def test_count_drops_the_padding():
    assert unpack_int4(bytes.fromhex("f2 70 00"), 5).tolist() == [2, -1, 0, 7, 0]


def test_a_numpy_array_of_any_shape_is_packed_in_order():
    codes = np.array([[2, -1], [0, 7]], dtype=np.int8)
    assert pack_int4(codes) == bytes.fromhex("f2 70")


def test_asking_for_more_codes_than_the_bytes_hold_is_refused():
    with pytest.raises(ValueError, match="2 bytes hold 4"):
        unpack_int4(bytes.fromhex("f2 70"), 5)
