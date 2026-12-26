import json
import sys

import pytest

from quantkit.cli import main


@pytest.fixture
def in_labs(labs_root, monkeypatch):
    monkeypatch.chdir(labs_root)
    return labs_root


def _init(extra=()):
    return main(["manifest", "init", "--module", "m1", "--model", "classifier", "--parameters", "12",
                 "--data", "five-sentences", "--test-split", "sentences.txt", "--test-count", "5",
                 "--runtime", "onnxruntime", "--device-id", "test-machine", *extra])


CARD = """# Baseline card

## Model
classifier

## Workload
five sentences

## Hardware
a laptop

## Three measurements
- size
- memory
- predictions
"""


def test_pins_prints_the_model_revision(in_labs, capsys):
    assert main(["pins"]) == 0
    assert "0" * 40 in capsys.readouterr().out


def test_pins_reports_a_missing_tool_without_failing_before_it_is_needed(in_labs, capsys):
    assert main(["pins", "--module", "m1"]) == 0
    assert "needed from m8" in capsys.readouterr().out


def test_pins_exits_2_when_a_needed_tool_is_missing(in_labs):
    assert main(["pins", "--module", "m8"]) == 2


def test_pins_exits_2_outside_a_labs_tree(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(["pins"]) == 2


def test_manifest_init_writes_the_file(in_labs):
    assert _init() == 0
    m = json.loads((in_labs / "m1" / "work" / "manifest.json").read_text())
    assert m["module"] == "m1" and m["model"]["key"] == "classifier"


def test_manifest_init_with_an_unknown_model_exits_2(in_labs):
    assert main(["manifest", "init", "--module", "m1", "--model", "nope", "--parameters", "1",
                 "--data", "d", "--test-split", "s", "--test-count", "1", "--runtime", "r"]) == 2


def test_measure_size_without_a_manifest_exits_2(in_labs, tiny_onnx):
    assert main(["measure", "size", str(tiny_onnx), "--module", "m1", "--precision", "fp32"]) == 2


def test_measure_size_appends_a_record(in_labs, tiny_onnx, capsys):
    _init()
    assert main(["measure", "size", str(tiny_onnx), "--module", "m1", "--precision", "fp32"]) == 0
    line = (in_labs / "m1" / "work" / "results.jsonl").read_text().strip()
    rec = json.loads(line)
    assert rec["metric"] == "file_bytes" and rec["value"] == tiny_onnx.stat().st_size
    assert rec["artifact"]["precision"] == "fp32"


def test_measure_size_by_dtype_prints_each_dtype(in_labs, tiny_onnx, capsys):
    _init()
    main(["measure", "size", str(tiny_onnx), "--module", "m1", "--precision", "fp32", "--by-dtype"])
    out = capsys.readouterr().out
    assert "FLOAT" in out and "INT8" in out


def test_measure_size_of_a_missing_file_exits_2(in_labs):
    _init()
    assert main(["measure", "size", "nope.onnx", "--module", "m1", "--precision", "fp32"]) == 2


def test_measure_size_rejects_an_unknown_precision_label(in_labs, tiny_onnx):
    _init()
    assert main(["measure", "size", str(tiny_onnx), "--module", "m1", "--precision", "tiny"]) == 2


def test_measure_memory_appends_a_record(in_labs, tiny_onnx):
    _init()
    code = main(["measure", "memory", "--module", "m1", "--precision", "fp32", "--artifact", str(tiny_onnx),
                 "--", sys.executable, "-c", "x = bytearray(50_000_000)"])
    assert code == 0
    rec = json.loads((in_labs / "m1" / "work" / "results.jsonl").read_text().strip())
    assert rec["metric"] == "peak_rss_bytes" and rec["value"] > 50_000_000


def test_measure_memory_exits_2_when_the_child_fails(in_labs, tiny_onnx):
    _init()
    code = main(["measure", "memory", "--module", "m1", "--precision", "fp32", "--artifact", str(tiny_onnx),
                 "--", sys.executable, "-c", "raise SystemExit(1)"])
    assert code == 2
    assert not (in_labs / "m1" / "work" / "results.jsonl").exists()


def test_check_exits_2_without_a_work_folder(in_labs):
    assert main(["check", "m1"]) == 2


def test_check_exits_1_when_the_baseline_card_is_missing(in_labs, tiny_onnx, capsys):
    _init()
    main(["measure", "size", str(tiny_onnx), "--module", "m1", "--precision", "fp32"])
    assert main(["check", "m1"]) == 1
    assert "baseline-card.md" in capsys.readouterr().out


def test_check_exits_1_when_a_card_heading_is_missing(in_labs, tiny_onnx, capsys):
    _init()
    main(["measure", "size", str(tiny_onnx), "--module", "m1", "--precision", "fp32"])
    report = in_labs / "m1" / "work" / "report"
    report.mkdir()
    (report / "baseline-card.md").write_text(CARD.replace("## Hardware", "## Machine"))
    assert main(["check", "m1"]) == 1
    assert "Hardware" in capsys.readouterr().out


def test_check_exits_0_when_everything_is_in_place(in_labs, tiny_onnx):
    _init()
    main(["measure", "size", str(tiny_onnx), "--module", "m1", "--precision", "fp32"])
    report = in_labs / "m1" / "work" / "report"
    report.mkdir()
    (report / "baseline-card.md").write_text(CARD)
    assert main(["check", "m1"]) == 0


def test_check_exits_1_when_the_manifest_changed_after_measuring(in_labs, tiny_onnx, capsys):
    _init()
    main(["measure", "size", str(tiny_onnx), "--module", "m1", "--precision", "fp32"])
    report = in_labs / "m1" / "work" / "report"
    report.mkdir()
    (report / "baseline-card.md").write_text(CARD)
    _init(["--threads", "4"])
    assert main(["check", "m1"]) == 1
    assert "manifest" in capsys.readouterr().out


def test_bad_arguments_exit_2(in_labs):
    assert main(["measure", "nonsense"]) == 2


def test_check_exits_1_when_a_card_section_is_empty(in_labs, tiny_onnx, capsys):
    _init()
    main(["measure", "size", str(tiny_onnx), "--module", "m1", "--precision", "fp32"])
    report = in_labs / "m1" / "work" / "report"
    report.mkdir()
    (report / "baseline-card.md").write_text(CARD.replace("a laptop\n", ""))
    assert main(["check", "m1"]) == 1
    assert "Hardware" in capsys.readouterr().out
