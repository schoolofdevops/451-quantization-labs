from pathlib import Path

import pytest

from quantkit.pins import KitError
from quantkit.ref.verify import load_implementation, verify

LABS = Path(__file__).resolve().parents[1]
REFERENCE = LABS / "quantkit" / "ref" / "affine.py"


def _copy(tmp_path, old=None, new=None):
    source = REFERENCE.read_text()
    if old is not None:
        assert old in source, f"the reference no longer contains: {old}"
        source = source.replace(old, new)
    path = tmp_path / "affine.py"
    path.write_text(source)
    return path


def test_the_reference_agrees_with_itself(tmp_path):
    results = verify(load_implementation(_copy(tmp_path)), LABS)
    assert len(results) == 10
    assert [problem for _, problem in results] == [None] * 10


def test_a_quantizer_without_a_clamp_fails_the_clipped_case_only(tmp_path):
    path = _copy(tmp_path, "np.clip(q, qmin, qmax)", "q")
    failed = [name for name, problem in verify(load_implementation(path), LABS) if problem]
    assert failed == ["row 0 of W, range clipped to -0.52..0.52, 4 bits"]


def test_a_missing_all_zero_guard_fails_both_all_zero_cases(tmp_path):
    path = _copy(tmp_path, "if lo == hi:", "if False:")
    results = dict(verify(load_implementation(path), LABS))
    failed = [name for name, problem in results.items() if problem]
    assert failed == ["all-zero tensor, asymmetric", "all-zero tensor, symmetric"]
    assert results["all-zero tensor, asymmetric"] == "ZeroDivisionError: float division by zero"
    assert results["all-zero tensor, symmetric"] == "scale is 0.0, the reference gives 1.0"


def test_a_wrong_zero_point_is_named(tmp_path):
    path = _copy(tmp_path, "int(round(qmin - lo / scale))", "0")
    results = dict(verify(load_implementation(path), LABS))
    assert results["X, asymmetric, 8 bits"] == "zero point is 0, the reference gives -128"
    assert results["row 0 of W, symmetric, 8 bits"] is None


def test_a_file_that_is_missing_a_function_cannot_be_verified(tmp_path):
    path = tmp_path / "affine.py"
    path.write_text("def quantize(x, scale, zero_point, qmin, qmax):\n    return x\n")
    with pytest.raises(KitError, match="choose_qparams"):
        load_implementation(path)


def test_a_missing_file_cannot_be_verified(tmp_path):
    with pytest.raises(KitError, match="not found"):
        load_implementation(tmp_path / "nope.py")


def test_a_file_that_does_not_import_cannot_be_verified(tmp_path):
    path = tmp_path / "affine.py"
    path.write_text("def broken(:\n")
    with pytest.raises(KitError, match="SyntaxError"):
        load_implementation(path)


# ---------- the integer functions of module 3 ----------

INTEGER = LABS / "quantkit" / "ref" / "integer.py"


def _integer(tmp_path, old=None, new=None):
    source = INTEGER.read_text()
    if old is not None:
        assert old in source, f"the reference no longer contains: {old}"
        source = source.replace(old, new)
    path = tmp_path / "intlayer.py"
    path.write_text(source)
    return path


def test_the_integer_reference_agrees_with_itself(tmp_path):
    results = verify(load_implementation(_integer(tmp_path), "integer"), LABS, "integer")
    assert len(results) == 11
    assert [problem for _, problem in results] == [None] * 11


def test_codes_left_in_int8_fail_and_the_message_shows_both_sums(tmp_path):
    path = _integer(tmp_path, "np.asarray(q_x).astype(np.int32) - np.int32(x_zp)", "np.asarray(q_x) - x_zp")
    results = dict(verify(load_implementation(path, "integer"), LABS, "integer"))
    assert results["accumulate: input 0 against row 0 of W"] == "gives -865, the reference gives 3743"
    assert results["accumulate: 16 inputs and 4 outputs, with a bias"].endswith("of 64 sums differ from the reference")
    assert results["accumulate: weight zero point 5"] is None
    assert results["pack_int4: eight codes"] is None


def test_unpacking_without_sign_extension_fails_the_unpack_cases_only(tmp_path):
    path = _integer(tmp_path, "np.where(halves > 7, halves - 16, halves)", "halves")
    results = dict(verify(load_implementation(path, "integer"), LABS, "integer"))
    failed = [name for name, problem in results.items() if problem]
    assert failed == ["unpack_int4: all sixteen values", "unpack_int4: five codes from three bytes"]
    assert results["unpack_int4: five codes from three bytes"] == (
        "gives [2, 15, 0, 7, 0], the reference gives [2, -1, 0, 7, 0]")


def test_packing_without_padding_fails_the_odd_case_only(tmp_path):
    path = _integer(tmp_path, "if v.size % 2:", "if False:")
    results = dict(verify(load_implementation(path, "integer"), LABS, "integer"))
    failed = [name for name, problem in results.items() if problem]
    assert failed == ["pack_int4: five codes"]
    assert results["pack_int4: five codes"].startswith("ValueError: cannot reshape array of size 5")


def test_packing_high_half_first_is_named_with_the_bytes(tmp_path):
    path = _integer(tmp_path, "pairs[:, 0] | (pairs[:, 1] << 4)", "pairs[:, 1] | (pairs[:, 0] << 4)")
    results = dict(verify(load_implementation(path, "integer"), LABS, "integer"))
    assert results["pack_int4: eight codes"] == "packs to 2f 07 01 e0, the reference gives f2 70 10 0e"


def test_a_file_with_only_part_of_the_integer_functions_cannot_be_verified(tmp_path):
    path = tmp_path / "intlayer.py"
    path.write_text("def accumulate(q_x, q_w, bias_q, x_zp, w_zp):\n    return 0\n")
    with pytest.raises(KitError, match="int_linear, pack_int4, unpack_int4"):
        load_implementation(path, "integer")


def test_the_kind_of_file_is_told_from_the_functions_it_holds(tmp_path):
    from quantkit.ref.verify import kinds_in, load_module
    assert kinds_in(load_module(_copy(tmp_path))) == ["affine"]
    assert kinds_in(load_module(_integer(tmp_path))) == ["integer"]
    empty = tmp_path / "empty.py"
    empty.write_text("x = 1\n")
    with pytest.raises(KitError, match="none of the functions"):
        kinds_in(load_module(empty))


def test_functions_a_file_only_imports_do_not_decide_its_kind(tmp_path):
    from quantkit.ref.verify import kinds_in, load_module
    path = tmp_path / "mine.py"
    path.write_text("from quantkit.ref import quantize, dequantize\n\n"
                    "def quantize_groups(w, bits, group_size):\n    return w, 1\n")
    assert kinds_in(load_module(path)) == ["granularity"]
