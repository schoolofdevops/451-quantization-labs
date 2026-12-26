import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from quantkit import ref
from quantkit.cli import main

LABS = Path(__file__).resolve().parents[1]
REFERENCE = LABS / "quantkit" / "ref" / "integer.py"


@pytest.fixture
def in_labs(labs_root, monkeypatch):
    """The small labs tree with the shared tensor, a module-3 folder and a small layer file."""
    (labs_root / "shared" / "data").mkdir(parents=True)
    shutil.copy(LABS / "shared" / "data" / "shared-tensor.npz", labs_root / "shared" / "data")
    (labs_root / "m3").mkdir()
    shared = np.load(LABS / "shared" / "data" / "shared-tensor.npz")
    weight, x = shared["W"], shared["X"] - 1.0                  # inputs on both sides of zero
    w_scale, w_zp, *w_range = ref.choose_qparams(weight, bits=8, scheme="symmetric")
    x_scale, x_zp, *x_range = ref.choose_qparams(x, bits=8, scheme="asymmetric", signed=False)
    codes, x_codes = ref.quantize(weight, w_scale, w_zp, *w_range), ref.quantize(x, x_scale, x_zp, *x_range)
    np.savez(labs_root / "layer.npz", weight=weight, stored_codes=codes,
             stored_scale=np.float32(w_scale), stored_zero_point=np.int8(w_zp), input=x, input_codes=x_codes,
             input_scale=np.float32(x_scale), input_zero_point=np.uint8(x_zp),
             runtime_sums=ref.accumulate(x_codes, codes, 0, x_zp, w_zp),
             bias=np.array([0.50, -0.25, 0.10, -0.40], dtype=np.float32))
    np.savez(labs_root / "five.npz", v=np.array([0.2, -0.1, 0.0, 0.7, 0.05], dtype=np.float32))
    monkeypatch.chdir(labs_root)
    return labs_root


def _init():
    return main(["manifest", "init", "--module", "m3", "--model", "classifier", "--data", "layer",
                 "--runtime", "numpy", "--device-id", "test-machine"])


def _records(root):
    path = root / "m3" / "work" / "results.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []


def _broken(root, old, new):
    source = REFERENCE.read_text()
    assert old in source
    (root / "mine.py").write_text(source.replace(old, new))
    return "mine.py"


# ---------- qk ref linear ----------

def test_linear_names_the_data_type_at_every_stage(in_labs, capsys):
    assert main(["ref", "linear", "layer.npz"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "layer.npz  w8a8  using the reference in the kit"
    assert out[1].startswith("  weights      4 x 8  INT8 codes, zero point 0  32 bytes")
    assert out[2].startswith("  activations  16 x 8  UINT8 codes, zero point ")
    assert out[3].startswith("  accumulator  INT32  largest sum ")
    assert f"worst case {8 * 255 * 127} (19 bits)" in out[3]
    assert out[4] == "  identical sums  64 of 64  compared with the sums ONNX Runtime computed"
    assert out[5].startswith("  output FP32  sums times ") and "sqnr_db " in out[5]
    assert out[6].startswith("  output INT8  int_linear, bias as INT32  sqnr_db ")
    assert len(out) == 7


def test_linear_exits_1_when_the_sums_differ_from_the_runtime(in_labs, capsys):
    mine = _broken(in_labs, "np.asarray(q_x).astype(np.int32) - np.int32(x_zp)", "np.asarray(q_x) - x_zp")
    assert main(["ref", "linear", "layer.npz", "--impl", mine]) == 1
    out = capsys.readouterr().out
    assert "using mine.py" in out
    assert "of 64  compared with the sums ONNX Runtime computed" in out and "64 of 64" not in out


def test_linear_records_the_output_error_as_simulated(in_labs, capsys):
    _init()
    assert main(["ref", "linear", "layer.npz", "--module", "m3"]) == 0
    assert "recorded 2 results in m3/work/results.jsonl (evidence: simulated)" in capsys.readouterr().out
    records = _records(in_labs)
    assert [r["metric"] for r in records] == ["output_mse", "sqnr_db"]
    assert {r["evidence"] for r in records} == {"simulated"}
    assert {r["artifact"]["precision"] for r in records} == {"w8a8"}
    assert records[1]["unit"] == "dB" and records[1]["value"] > 20


def test_linear_refuses_to_record_without_a_manifest(in_labs):
    assert main(["ref", "linear", "layer.npz", "--module", "m3"]) == 2
    assert _records(in_labs) == []


def test_linear_w4a16_has_no_integer_accumulator(in_labs, capsys):
    _init()
    capsys.readouterr()
    assert main(["ref", "linear", "layer.npz", "--precision", "w4a16", "--module", "m3"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "layer.npz  w4a16  using the reference in the kit"
    assert out[1].startswith("  weights      4 x 8  INT4 codes packed two to a byte, scale 0.27  16 bytes")
    assert out[2] == "  activations  16 x 8  FP16 values"
    assert out[3] == "  accumulator  none: the codes are unpacked, multiplied by the scale and computed in FP16"
    assert out[4].startswith("  output FP16  sqnr_db ")
    assert not any("identical sums" in line for line in out)
    assert {r["artifact"]["precision"] for r in _records(in_labs)} == {"w4a16"}


def test_linear_w4a8_keeps_the_integer_path_and_has_nothing_to_compare_with(in_labs, capsys):
    assert main(["ref", "linear", "layer.npz", "--precision", "w4a8"]) == 0
    out = capsys.readouterr().out
    assert "INT4 codes packed two to a byte" in out and "accumulator  INT32" in out
    assert f"worst case {8 * 255 * 7}" in out and "identical sums" not in out


def test_linear_with_a_clipped_weight_range(in_labs, capsys):
    assert main(["ref", "linear", "layer.npz", "--precision", "w4a16", "--clip", "-0.6", "0.6"]) == 0
    assert "scale 0.0857143" in capsys.readouterr().out


@pytest.mark.parametrize("precision", ["int8", "w9a8", "w8a4", "w8"])
def test_linear_rejects_a_precision_it_cannot_run(in_labs, precision):
    assert main(["ref", "linear", "layer.npz", "--precision", precision]) == 2


def test_linear_names_the_arrays_a_file_lacks(in_labs, capsys):
    assert main(["ref", "linear", "shared/data/shared-tensor.npz"]) == 2
    assert "input_codes" in capsys.readouterr().err


def test_linear_runs_packed_weights_through_the_learners_functions(in_labs, capsys):
    mine = _broken(in_labs, "np.where(halves > 7, halves - 16, halves)", "halves")
    main(["ref", "linear", "layer.npz", "--precision", "w4a16"])
    good = capsys.readouterr().out.splitlines()[4]
    main(["ref", "linear", "layer.npz", "--precision", "w4a16", "--impl", mine])
    assert capsys.readouterr().out.splitlines()[4] != good


# ---------- qk ref pack ----------

def test_pack_reports_bytes_and_the_round_trip(in_labs, capsys):
    assert main(["ref", "pack", "shared/data/shared-tensor.npz", "--key", "W", "--row", "0"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "shared-tensor.npz[W row 0]  int4  symmetric  packed with the reference in the kit"
    assert out[1] == "  codes 8  packed bytes 4  bits per weight 4.00"
    assert out[2] == "  unpacked and compared  8 of 8 identical"
    assert out[3] == "  the same weights  FP32 32 bytes  FP16 or BF16 16 bytes  INT8 8 bytes"


def test_pack_of_an_odd_count_rounds_the_bytes_up(in_labs, capsys):
    assert main(["ref", "pack", "five.npz", "--key", "v"]) == 0
    out = capsys.readouterr().out
    assert "codes 5  packed bytes 3  bits per weight 4.80" in out and "5 of 5 identical" in out


def test_pack_exits_1_when_the_codes_do_not_come_back(in_labs, capsys):
    mine = _broken(in_labs, "np.where(halves > 7, halves - 16, halves)", "halves")
    assert main(["ref", "pack", "shared/data/shared-tensor.npz", "--key", "W", "--impl", mine]) == 1
    assert "of 32 identical" in capsys.readouterr().out


def test_pack_refuses_more_than_four_bits(in_labs, capsys):
    assert main(["ref", "pack", "shared/data/shared-tensor.npz", "--key", "W", "--bits", "8"]) == 2
    assert "4 bits" in capsys.readouterr().err


def test_pack_records_bits_per_weight(in_labs, capsys):
    _init()
    assert main(["ref", "pack", "shared/data/shared-tensor.npz", "--key", "W", "--module", "m3"]) == 0
    assert "recorded 1 result in m3/work/results.jsonl (evidence: simulated)" in capsys.readouterr().out
    (record,) = _records(in_labs)
    assert (record["metric"], record["value"], record["unit"]) == ("bits_per_weight", 4.0, "bits")
    assert record["artifact"]["precision"] == "int4"


# ---------- qk ref verify and qk check for module 3 ----------

def test_ref_verify_checks_the_integer_functions_of_a_module_3_file(in_labs, capsys):
    shutil.copy(REFERENCE, in_labs / "intlayer.py")
    assert main(["ref", "verify", "intlayer.py"]) == 0
    out = capsys.readouterr().out
    assert out.count("PASS") == 11 and "11 of 11 cases agree with the reference" in out


def test_ref_verify_exits_1_for_a_broken_integer_file(in_labs, capsys):
    mine = _broken(in_labs, "if v.size % 2:", "if False:")
    assert main(["ref", "verify", mine]) == 1
    out = capsys.readouterr().out
    assert "FAIL  pack_int4: five codes: ValueError" in out and "10 of 11 cases agree" in out


def test_ref_verify_exits_2_for_half_an_integer_file(in_labs, capsys):
    (in_labs / "mine.py").write_text("def accumulate(q_x, q_w, bias_q, x_zp, w_zp):\n    return 0\n")
    assert main(["ref", "verify", "mine.py"]) == 2
    assert "int_linear" in capsys.readouterr().err


def test_check_m3_needs_the_wrap_prediction(in_labs, capsys):
    _init()
    main(["ref", "linear", "layer.npz", "--module", "m3"])
    capsys.readouterr()
    assert main(["check", "m3"]) == 1
    assert "no prediction for step m3-wrap" in capsys.readouterr().out
    main(["predict", "m3-wrap", "--answer", "237"])
    main(["predict", "m3-wrap", "--observed", "-19"])
    capsys.readouterr()
    assert main(["check", "m3"]) == 0
