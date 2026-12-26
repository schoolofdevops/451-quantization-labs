import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from quantkit.cli import main
from quantkit.ref.verify import kinds_in, load_implementation, load_module, verify

LABS = Path(__file__).resolve().parents[1]
REFERENCE = LABS / "quantkit" / "ref" / "granularity.py"


@pytest.fixture
def in_labs(labs_root, monkeypatch):
    """The small labs tree with the shared tensor, a module-4 folder and a small layer file."""
    (labs_root / "shared" / "data").mkdir(parents=True)
    shutil.copy(LABS / "shared" / "data" / "shared-tensor.npz", labs_root / "shared" / "data")
    (labs_root / "m4").mkdir()
    shared = np.load(LABS / "shared" / "data" / "shared-tensor.npz")
    weight = shared["W"].copy()
    weight[2] *= 10                                             # one large channel
    np.savez(labs_root / "layer.npz", weight=weight, input=shared["X"],
             bias=np.array([0.50, -0.25, 0.10, -0.40], dtype=np.float32))
    monkeypatch.chdir(labs_root)
    return labs_root


def _init():
    return main(["manifest", "init", "--module", "m4", "--model", "classifier", "--data", "layer",
                 "--runtime", "numpy", "--device-id", "test-machine"])


def _records(root):
    path = root / "m4" / "work" / "results.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []


def _changed(root, old, new):
    source = REFERENCE.read_text()
    assert old in source, f"the reference no longer contains: {old}"
    (root / "mine.py").write_text(source.replace(old, new))
    return "mine.py"


SWEEP = ["ref", "sweep", "layer.npz", "--bits", "4", "--groups", "tensor", "channel", "4", "2", "1"]


# ---------- qk ref sweep ----------

def test_sweep_prints_storage_and_both_errors_side_by_side(in_labs, capsys):
    assert main(SWEEP) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "layer.npz[weight]  int4  symmetric  4 x 8  using the reference in the kit"
    assert out[1].split() == ["granularity", "group", "size", "payload", "metadata", "total", "bits/weight",
                              "weight_mse", "output_mse", "output_sqnr_db"]
    assert out[2].split()[:7] == ["per-tensor", "32", "16", "4", "20", "5.00", "3.689e-02"]
    assert out[3].split()[:8] == ["per-channel", "8", "16", "16", "32", "8.00", "1.110e-02", "1.705e-01"]
    assert out[4].split()[:6] == ["per-group", "4", "16", "32", "48", "12.00"]
    assert out[6].split()[:6] == ["per-group", "1", "16", "128", "144", "36.00"]
    assert float(out[6].split()[6]) < 1e-12 and float(out[6].split()[8]) > 100    # a scale per weight: no error
    assert out[7] == "  the same weights as FP32  128 bytes"
    assert len(out) == 8


def test_sweep_takes_group_sizes_as_numbers_too(in_labs, capsys):
    main(SWEEP)
    words = capsys.readouterr().out
    assert main(["ref", "sweep", "layer.npz", "--bits", "4", "--groups", "32", "8", "4", "2", "1"]) == 0
    assert capsys.readouterr().out == words


def test_sweep_output_sqnr_counts_the_bias_in_the_signal(in_labs, capsys):
    main(["ref", "sweep", "layer.npz", "--bits", "4", "--groups", "channel"])
    with_bias = float(capsys.readouterr().out.splitlines()[2].split()[-1])
    arrays = np.load("layer.npz")
    np.savez("no-bias.npz", weight=arrays["weight"], input=arrays["input"])
    main(["ref", "sweep", "no-bias.npz", "--bits", "4", "--groups", "channel"])
    without = float(capsys.readouterr().out.splitlines()[2].split()[-1])
    y = arrays["input"] @ arrays["weight"].T
    assert without == pytest.approx(10 * np.log10(np.mean(y ** 2) / 0.17051), abs=0.01)
    assert with_bias != without


def test_sweep_names_the_best_setting_within_a_budget(in_labs, capsys):
    assert main(SWEEP + ["--budget", "50"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[1].split()[-1] == "budget"
    assert [line.split()[-1] for line in out[2:7]] == ["fits", "fits", "fits", "over", "over"]
    assert out[8] == ("  budget 50 bytes  3 of 5 settings fit  "
                      "lowest output_mse within budget: group size 4 (48 bytes)")


def test_sweep_exits_1_when_nothing_fits_the_budget(in_labs, capsys):
    assert main(SWEEP + ["--budget", "19"]) == 1
    assert "budget 19 bytes  0 of 5 settings fit" in capsys.readouterr().out


def test_sweep_records_three_results_per_setting(in_labs, capsys):
    _init()
    capsys.readouterr()
    assert main(SWEEP + ["--module", "m4"]) == 0
    assert "recorded 15 results in m4/work/results.jsonl (evidence: simulated)" in capsys.readouterr().out
    records = _records(in_labs)
    assert [r["metric"] for r in records[:3]] == ["bits_per_weight", "weight_mse", "output_mse"]
    assert [r["slice"] for r in records[::3]] == ["group:32", "group:8", "group:4", "group:2", "group:1"]
    assert {r["evidence"] for r in records} == {"simulated"}
    assert {r["artifact"]["precision"] for r in records} == {"int4"}
    assert records[0]["value"] == 5.0 and records[0]["unit"] == "bits"
    assert "granularity=per-tensor" in records[0]["note"] and "metadata_bytes=4" in records[0]["note"]
    assert main(["check", "m4"]) == 1                           # the prediction of the lab is still missing
    assert "m4-metadata" in capsys.readouterr().out


def test_sweep_refuses_to_record_without_a_manifest(in_labs):
    assert main(SWEEP + ["--module", "m4"]) == 2
    assert _records(in_labs) == []


def test_sweep_runs_the_learners_function(in_labs, capsys):
    mine = _changed(in_labs, "scale_count * scale_bytes", "2 * scale_count * scale_bytes")
    assert main(SWEEP + ["--impl", mine]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0].endswith("using mine.py")
    assert out[3].split()[:5] == ["per-channel", "8", "16", "32", "48"]


def test_sweep_says_which_key_a_learners_row_lacks(in_labs, capsys):
    mine = _changed(in_labs, '"metadata_bytes": scale_count * scale_bytes,', "")
    assert main(SWEEP + ["--impl", mine]) == 2
    assert "metadata_bytes" in capsys.readouterr().err


def test_sweep_reads_other_arrays_when_asked(in_labs, capsys):
    assert main(["ref", "sweep", "shared/data/shared-tensor.npz", "--key", "W", "--inputs", "X", "--bits", "8",
                 "--groups", "tensor", "channel"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("shared-tensor.npz[W]  int8  symmetric  4 x 8")
    assert out[2].split()[:5] == ["per-tensor", "32", "32", "4", "36"]


@pytest.mark.parametrize("arguments", [
    ["--groups", "3"], ["--groups", "rows"], ["--groups", "8", "--bits", "9"], ["--groups", "8", "--key", "nope"],
    ["--groups", "8", "--inputs", "nope"], ["--groups", "8", "--budget", "0"],
])
def test_sweep_exits_2_on_arguments_it_cannot_use(in_labs, arguments):
    assert main(["ref", "sweep", "layer.npz"] + arguments) == 2


def test_sweep_exits_2_on_a_missing_file(in_labs):
    assert main(["ref", "sweep", "nope.npz", "--groups", "8"]) == 2


# ---------- qk ref tokens ----------

def test_tokens_compares_one_scale_with_one_per_token(in_labs, capsys):
    assert main(["ref", "tokens", "layer.npz"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "layer.npz[input]  uint8  asymmetric  16 tokens x 8 values"
    assert out[1].split() == ["granularity", "scales", "input_mse", "output_mse", "output_sqnr_db"]
    assert out[2].split()[:2] == ["per-tensor", "1"] and out[3].split()[:2] == ["per-token", "16"]
    assert float(out[3].split()[3]) < float(out[2].split()[3])
    assert out[4].split() == ["token", "largest", "magnitude", "per-tensor", "sqnr_db", "per-token", "sqnr_db"]
    assert len(out) == 5 + 16
    assert out[5].split()[:2] == ["0", "3.05"]


def test_tokens_exits_2_when_the_file_has_no_input(in_labs):
    assert main(["ref", "tokens", "shared/data/shared-tensor.npz"]) == 2


# ---------- qk ref verify, for a file with the grouping functions ----------

def test_the_grouping_reference_agrees_with_itself():
    results = verify(load_implementation(REFERENCE, "granularity"), LABS, "granularity")
    assert len(results) == 9
    assert [problem for _, problem in results] == [None] * 9


def test_a_file_with_the_grouping_functions_is_told_apart():
    assert kinds_in(load_module(REFERENCE)) == ["granularity"]


def test_a_sweep_that_forgets_the_scales_fails_every_sweep_case(in_labs):
    mine = _changed(in_labs, "scale_count * scale_bytes", "0")
    results = verify(load_implementation(mine, "granularity"), LABS, "granularity")
    failed = [name for name, problem in results if problem]
    assert failed == [name for name, _ in results if name.startswith("sweep_granularity")]
    assert "metadata_bytes is 0, the reference gives 4" in dict(results)[failed[0]]


def test_scales_on_the_wrong_axis_fail_the_grouping_cases(in_labs):
    mine = _changed(in_labs, "max(axis=1, keepdims=True)", "max(axis=0, keepdims=True)")
    results = dict(verify(load_implementation(mine, "granularity"), LABS, "granularity"))
    assert results["quantize_groups: one scale per output channel"] == "makes 8 scales, the reference makes 4"


def test_verify_command_checks_a_grouping_file(in_labs, capsys):
    shutil.copy(REFERENCE, in_labs / "mine.py")
    assert main(["ref", "verify", "mine.py"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "PASS  quantize_groups: one scale for the tensor"
    assert out[-1] == "9 of 9 cases agree with the reference"


def test_the_prediction_step_of_module_4_is_registered(in_labs, capsys):
    assert main(["predict", "m4-metadata", "--answer", "16"]) == 0
    out = capsys.readouterr().out
    assert "one FP32 scale for every weight" in out and "wrote m4/work/predictions.jsonl" in out
