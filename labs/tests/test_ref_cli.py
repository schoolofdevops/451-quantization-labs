import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from quantkit.cli import main

LABS = Path(__file__).resolve().parents[1]
REFERENCE = LABS / "quantkit" / "ref" / "affine.py"


@pytest.fixture
def in_labs(labs_root, monkeypatch):
    """The small labs tree, with the shared tensor in place and one module-2 folder."""
    (labs_root / "shared" / "data").mkdir(parents=True)
    shutil.copy(LABS / "shared" / "data" / "shared-tensor.npz", labs_root / "shared" / "data")
    (labs_root / "m2").mkdir()
    monkeypatch.chdir(labs_root)
    return labs_root


def _init():
    return main(["manifest", "init", "--module", "m2", "--model", "classifier", "--data", "shared-tensor",
                 "--runtime", "numpy", "--device-id", "test-machine"])


def _records(root):
    path = root / "m2" / "work" / "results.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


TENSOR = ["shared/data/shared-tensor.npz", "--key", "W"]


# ---------- qk manifest init, for a module with no model run and no test split ----------

def test_manifest_init_needs_neither_a_parameter_count_nor_a_test_split(in_labs):
    assert _init() == 0
    m = json.loads((in_labs / "m2" / "work" / "manifest.json").read_text())
    assert m["model"]["parameters"] is None and m["data"]["test"] is None
    assert m["runtime"]["name"] == "numpy" and m["runtime"]["version"]


def test_manifest_init_refuses_half_a_test_split(in_labs):
    assert main(["manifest", "init", "--module", "m2", "--model", "classifier", "--data", "d",
                 "--runtime", "numpy", "--test-split", "test"]) == 2


# ---------- qk ref quantize ----------

def test_ref_quantize_prints_the_qparams_and_the_error_report(in_labs, capsys):
    assert main(["ref", "quantize", *TENSOR, "--row", "0", "--bits", "4", "--scheme", "symmetric"]) == 0
    out = capsys.readouterr().out
    assert "shared-tensor.npz[W row 0]  int4  symmetric" in out
    assert "scale 0.27  zero point 0  codes -7 to 7  distinct codes used 6" in out
    assert "rounding_error_max 0.120000  clipped_count 0" in out
    assert "sqnr_db 20.26" in out
    assert not (in_labs / "m2" / "work").exists()          # nothing is recorded without --module


def test_ref_quantize_brief_prints_one_line(in_labs, capsys):
    main(["ref", "quantize", *TENSOR, "--row", "0", "--bits", "4", "--scheme", "symmetric", "--brief"])
    out = capsys.readouterr().out
    assert out == "bits 4  scale 0.270000  distinct codes 6  clipped_count 0  rounding_error_max 0.120000  sqnr_db 20.26\n"


def test_ref_quantize_with_a_clipped_range_counts_what_was_clipped(in_labs, capsys):
    main(["ref", "quantize", *TENSOR, "--row", "0", "--bits", "4", "--scheme", "symmetric",
          "--clip", "-0.52", "0.52"])
    assert "clipped_count 1" in capsys.readouterr().out


def test_ref_quantize_records_four_simulated_results(in_labs, capsys):
    _init()
    assert main(["ref", "quantize", *TENSOR, "--bits", "8", "--scheme", "symmetric", "--module", "m2"]) == 0
    assert "recorded 4 results in m2/work/results.jsonl (evidence: simulated)" in capsys.readouterr().out
    records = _records(in_labs)
    assert [r["metric"] for r in records] == ["weight_mse", "sqnr_db", "clipped_count", "rounding_error_max"]
    assert {r["evidence"] for r in records} == {"simulated"}
    assert {r["artifact"]["precision"] for r in records} == {"int8"}
    assert records[0]["artifact"]["name"] == "shared-tensor.npz"
    assert "scheme=symmetric" in records[0]["note"] and "key=W" in records[0]["note"]
    assert records[1]["value"] == pytest.approx(41.8834, abs=1e-3)


def test_ref_quantize_refuses_to_record_without_a_manifest(in_labs):
    assert main(["ref", "quantize", *TENSOR, "--bits", "8", "--module", "m2"]) == 2


def test_ref_quantize_does_not_record_an_infinite_sqnr(in_labs):
    _init()
    np.savez(in_labs / "zeros.npz", w=np.zeros(4, dtype=np.float32))
    assert main(["ref", "quantize", "zeros.npz", "--key", "w", "--module", "m2"]) == 0
    assert [r["metric"] for r in _records(in_labs)] == ["weight_mse", "clipped_count", "rounding_error_max"]


def test_ref_quantize_runs_the_learners_file_when_asked(in_labs, capsys):
    (in_labs / "m2" / "starter").mkdir()
    mine = in_labs / "m2" / "starter" / "affine.py"
    mine.write_text(REFERENCE.read_text().replace("max(abs(lo), abs(hi)) / qmax", "2 * max(abs(lo), abs(hi)) / qmax"))
    assert main(["ref", "quantize", *TENSOR, "--row", "0", "--bits", "4", "--scheme", "symmetric",
                 "--impl", "m2/starter/affine.py"]) == 0
    out = capsys.readouterr().out
    assert "using m2/starter/affine.py" in out and "scale 0.54  zero point" in out


def test_ref_quantize_names_the_keys_when_the_key_is_wrong(in_labs, capsys):
    assert main(["ref", "quantize", "shared/data/shared-tensor.npz", "--key", "weights"]) == 2
    assert "W, X" in capsys.readouterr().err


def test_ref_quantize_of_a_missing_file_exits_2(in_labs):
    assert main(["ref", "quantize", "nope.npz", "--key", "W"]) == 2


def test_ref_quantize_rejects_a_bit_width_the_reference_does_not_support(in_labs):
    assert main(["ref", "quantize", *TENSOR, "--bits", "16"]) == 2


# ---------- qk ref verify ----------

def test_ref_verify_exits_0_when_every_case_agrees(in_labs, capsys):
    shutil.copy(REFERENCE, in_labs / "mine.py")
    assert main(["ref", "verify", "mine.py"]) == 0
    out = capsys.readouterr().out
    assert out.count("PASS") == 10 and "10 of 10 cases agree with the reference" in out


def test_ref_verify_exits_1_and_names_the_case_that_differs(in_labs, capsys):
    (in_labs / "mine.py").write_text(REFERENCE.read_text().replace("if lo == hi:", "if False:"))
    assert main(["ref", "verify", "mine.py"]) == 1
    out = capsys.readouterr().out
    assert "FAIL  all-zero tensor, asymmetric: ZeroDivisionError: float division by zero" in out
    assert "8 of 10 cases agree with the reference" in out


def test_ref_verify_exits_2_when_the_file_cannot_be_loaded(in_labs):
    assert main(["ref", "verify", "nope.py"]) == 2


# ---------- qk ref line ----------

def test_ref_line_draws_the_grid_and_a_summary(in_labs, capsys):
    assert main(["ref", "line", *TENSOR, "--row", "0", "--bits", "4"]) == 0
    out = capsys.readouterr().out
    lines = out.splitlines()
    assert lines[0] == "bits 4  symmetric  scale 0.270000  zero point 0  codes -7 to 7  (15 grid points)"
    assert lines[1].startswith("grid") and lines[1].count("|") == 15
    assert lines[-1] == "clipped_count 0  rounding_error_max 0.120000  sqnr_db 20.26"


def test_ref_line_with_a_clipped_range(in_labs, capsys):
    main(["ref", "line", *TENSOR, "--row", "0", "--bits", "4", "--clip", "-0.6", "0.6"])
    assert "clipped_count 1" in capsys.readouterr().out.splitlines()[-1]


# ---------- qk predict ----------

def test_predict_stores_the_answer_and_prints_the_question(in_labs, capsys):
    assert main(["predict", "m2-collide", "--answer", "0.05 0.12"]) == 0
    out = capsys.readouterr().out
    assert "question" in out and "predicted  0.05 0.12" in out and "m2/work/predictions.jsonl" in out
    record = json.loads((in_labs / "m2" / "work" / "predictions.jsonl").read_text())
    assert record["predicted"] == "0.05 0.12" and record["observed"] is None


def test_predict_accepts_an_answer_that_starts_with_a_minus_sign(in_labs):
    assert main(["predict", "m2-collide", "--answer", "-0.08 0.05 0.12"]) == 0
    assert main(["predict", "m2-collide", "--observed", "-0.08"]) == 0
    record = json.loads((in_labs / "m2" / "work" / "predictions.jsonl").read_text())
    assert record["predicted"] == "-0.08 0.05 0.12" and record["observed"] == "-0.08"


def test_predict_observed_reports_whether_it_matched(in_labs, capsys):
    main(["predict", "m2-collide", "--answer", "0.05 0.12"])
    assert main(["predict", "m2-collide", "--observed", "0.05 -0.08 0.12"]) == 0
    out = capsys.readouterr().out
    assert "observed   0.05 -0.08 0.12" in out and "matched    no" in out
    main(["predict", "m2-collide", "--observed", "0.12, 0.05"])
    assert "matched    yes" in capsys.readouterr().out


def test_predict_observed_before_a_prediction_exits_2(in_labs):
    assert main(["predict", "m2-collide", "--observed", "0.05"]) == 2


def test_predict_needs_exactly_one_of_answer_and_observed(in_labs):
    assert main(["predict", "m2-collide"]) == 2
    assert main(["predict", "m2-collide", "--answer", "a", "--observed", "b"]) == 2


def test_predict_with_an_unknown_step_exits_2(in_labs):
    assert main(["predict", "m2-nope", "--answer", "a"]) == 2


# ---------- qk check, for a module with a prediction and no written report ----------

def test_check_exits_1_until_the_prediction_is_stored(in_labs, capsys):
    _init()
    main(["ref", "quantize", *TENSOR, "--module", "m2"])
    capsys.readouterr()
    assert main(["check", "m2"]) == 1
    assert "predictions.jsonl: no prediction for step m2-collide" in capsys.readouterr().out
    main(["predict", "m2-collide", "--answer", "0.05 0.12"])
    capsys.readouterr()
    assert main(["check", "m2"]) == 0
    assert capsys.readouterr().out == "PASS  m2/work: manifest, result records and predictions are in place\n"


def test_check_reports_a_prediction_record_that_is_not_valid(in_labs, capsys):
    _init()
    main(["ref", "quantize", *TENSOR, "--module", "m2"])
    main(["predict", "m2-collide", "--answer", "0.05 0.12"])
    path = in_labs / "m2" / "work" / "predictions.jsonl"
    path.write_text(path.read_text().replace('"prediction/1"', '"prediction/9"'))
    capsys.readouterr()
    assert main(["check", "m2"]) == 1
    assert "predictions.jsonl line 1" in capsys.readouterr().out
