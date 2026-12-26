import math

import numpy as np
import pytest

from quantkit.ref import choose_qparams, dequantize, error_report, quantize

ROW = np.array([0.42, -0.31, 0.05, 1.89, -0.08, 0.27, -0.52, 0.12], dtype=np.float32)


def test_quantize_rounds_each_value_to_the_nearest_code():
    assert quantize(ROW, 0.05, 0, -128, 127).tolist() == [8, -6, 1, 38, -2, 5, -10, 2]


def test_quantize_clamps_codes_to_the_range():
    assert quantize(ROW, 0.05, 0, -8, 7).tolist() == [7, -6, 1, 7, -2, 5, -8, 2]


def test_quantize_rounds_half_to_even():
    ties = np.array([0.5, 1.5, 2.5, -0.5, -1.5], dtype=np.float32)
    assert quantize(ties, 1.0, 0, -128, 127).tolist() == [0, 2, 2, 0, -2]


def test_quantize_adds_the_zero_point():
    assert quantize(np.array([0.0, 1.0], dtype=np.float32), 0.5, -128, -128, 127).tolist() == [-128, -126]


def test_codes_are_stored_in_one_byte_signed_or_unsigned():
    assert quantize(ROW, 0.05, 0, -128, 127).dtype == np.int8
    unsigned = quantize(np.array([0.0, 3.0, 6.0], dtype=np.float32), 0.02, 0, 0, 255)
    assert unsigned.dtype == np.uint8
    assert unsigned.tolist() == [0, 150, 255]


def test_dequantize_returns_float32_values():
    back = dequantize(np.array([2, -1, 0, 7], dtype=np.int8), 0.27, 0)
    assert back.dtype == np.float32
    np.testing.assert_allclose(back, [0.54, -0.27, 0.0, 1.89], atol=1e-6)


def test_dequantize_subtracts_the_zero_point_without_overflow():
    back = dequantize(np.array([-128, -126, 127], dtype=np.int8), 0.5, -128)
    np.testing.assert_allclose(back, [0.0, 1.0, 127.5], atol=1e-6)


def test_symmetric_uses_a_balanced_range_and_zero_point_0():
    assert choose_qparams(ROW, bits=8, scheme="symmetric") == (pytest.approx(1.89 / 127), 0, -127, 127)
    assert choose_qparams(ROW, bits=4, scheme="symmetric") == (pytest.approx(0.27), 0, -7, 7)


def test_asymmetric_is_the_default_and_fits_the_range():
    scale, zero_point, qmin, qmax = choose_qparams(ROW)
    assert (qmin, qmax) == (-128, 127)
    assert scale == pytest.approx((1.89 + 0.52) / 255)
    assert zero_point == -73


def test_asymmetric_on_one_sided_data_puts_zero_at_the_lowest_code():
    x = np.array([0.0, 1.0, 2.55], dtype=np.float32)
    assert choose_qparams(x, bits=8, scheme="asymmetric") == (pytest.approx(0.01), -128, -128, 127)


def test_the_range_always_contains_zero_so_zero_is_exact():
    x = np.array([0.5, 1.0, 2.0], dtype=np.float32)
    scale, zero_point, qmin, qmax = choose_qparams(x, scheme="asymmetric")
    assert scale == pytest.approx(2.0 / 255) and zero_point == -128
    zero = dequantize(quantize(np.zeros(1, dtype=np.float32), scale, zero_point, qmin, qmax), scale, zero_point)
    assert zero.tolist() == [0.0]


def test_unsigned_ranges():
    x = np.array([0.0, 1.0, 2.55], dtype=np.float32)
    assert choose_qparams(x, scheme="asymmetric", signed=False) == (pytest.approx(0.01), 0, 0, 255)
    assert choose_qparams(x, scheme="symmetric", signed=False) == (pytest.approx(0.01), 0, 0, 255)


def test_an_all_zero_tensor_gives_scale_1_and_zero_point_0():
    zeros = np.zeros(8, dtype=np.float32)
    assert choose_qparams(zeros, scheme="asymmetric") == (1.0, 0, -128, 127)
    assert choose_qparams(zeros, scheme="symmetric") == (1.0, 0, -127, 127)


def test_clip_replaces_the_min_and_max_of_the_data():
    scale, zero_point, qmin, qmax = choose_qparams(ROW, bits=4, scheme="symmetric", clip=(-0.52, 0.52))
    assert (scale, zero_point, qmin, qmax) == (pytest.approx(0.52 / 7), 0, -7, 7)


def test_qparams_are_plain_python_numbers():
    scale, zero_point, qmin, qmax = choose_qparams(ROW)
    assert type(scale) is float and type(zero_point) is int and type(qmin) is int and type(qmax) is int


@pytest.mark.parametrize("bits", [1, 9])
def test_bit_widths_outside_2_to_8_are_rejected(bits):
    with pytest.raises(ValueError):
        choose_qparams(ROW, bits=bits)


def test_an_unknown_scheme_is_rejected():
    with pytest.raises(ValueError):
        choose_qparams(ROW, scheme="lopsided")


def test_error_report_has_exactly_the_four_contract_keys():
    report = error_report(ROW, 0.27, 0, -7, 7)
    assert set(report) == {"rounding_error_max", "clipped_count", "mse", "sqnr_db"}


def test_error_report_when_nothing_clips():
    report = error_report(ROW, 0.27, 0, -7, 7)
    assert report["clipped_count"] == 0
    assert report["rounding_error_max"] == pytest.approx(0.12, abs=1e-6)
    assert report["mse"] == pytest.approx(0.0049625, abs=1e-7)
    assert report["sqnr_db"] == pytest.approx(20.2562, abs=1e-3)


def test_error_report_keeps_rounding_error_and_clipping_apart():
    report = error_report(ROW, 0.05, 0, -8, 7)
    assert report["clipped_count"] == 3                                   # 0.42, 1.89 and -0.52
    assert report["rounding_error_max"] == pytest.approx(0.02, abs=1e-6)  # the five values inside the range
    assert report["mse"] == pytest.approx((0.07**2 + 0.01**2 + 0.0 + 1.54**2 + 3 * 0.02**2 + 0.12**2) / 8, abs=1e-6)


def test_error_report_of_an_exact_result_has_infinite_sqnr():
    report = error_report(np.array([0.0, 0.5, -1.0], dtype=np.float32), 0.5, 0, -127, 127)
    assert report["mse"] == 0.0 and math.isinf(report["sqnr_db"])
    assert error_report(np.zeros(4, dtype=np.float32), 1.0, 0, -127, 127)["rounding_error_max"] == 0.0


def test_error_report_when_every_value_clips():
    report = error_report(np.array([5.0, -5.0], dtype=np.float32), 0.1, 0, -7, 7)
    assert report["clipped_count"] == 2 and report["rounding_error_max"] == 0.0


def test_report_values_are_plain_python_numbers():
    report = error_report(ROW, 0.27, 0, -7, 7)
    assert type(report["clipped_count"]) is int
    assert all(type(report[k]) is float for k in ("rounding_error_max", "mse", "sqnr_db"))
