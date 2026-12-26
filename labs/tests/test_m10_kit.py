"""Kit additions first used in module 10: the torch environment builder, the `run/1` record, `qk measure quality
--runs`, `qk compare --arms`, `stats.mean` and the new metrics, `qk arms run` and `qk arms speed`, `.pt` sizes, the
torchao manifest, the m10 predictions and `qk check m10`, then the optional `qk ref nf4` and `qk ref merge`.

No test imports torch, downloads anything or builds an environment. The torch side is replaced by a stub runner (plain
Python) that writes fixture run folders, and the test images' labels are planted. The torch-side scripts are
exercised by `m10/verify.py` and the lab run, not here.
"""

import copy
import hashlib
import importlib.util
import json
import os
import re
import stat
import sys
from pathlib import Path

import numpy as np
import pytest

from quantkit.cli import PRECISIONS, main

LABS = Path(__file__).resolve().parents[1]
BANNED = re.compile(r"\b(rung|spine|shape)\b", re.IGNORECASE)


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, LABS / "shared" / "models" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---- get_torch_env.py ---------------------------------------------------------------------------------------------

CONSTRAINTS = "torch==2.16.0\ntorchao==0.18.0\nnumpy==2.5.5\n"
PROBE = {"versions": {"torch": "2.16.0", "torchao": "0.18.0", "numpy": "2.5.5"}, "engine": "onednn",
         "platform": "macOS-arm64"}


class FakeRun:
    """Stands in for subprocess.run: records each command line and its environment, answers the probe with JSON."""

    def __init__(self, fail_install=False):
        self.calls, self.fail_install = [], fail_install

    def __call__(self, command, **kwargs):
        self.calls.append({"command": list(command), "env": kwargs.get("env")})
        if command[:2] == ["uv", "venv"]:
            (Path(command[-1]) / "bin").mkdir(parents=True, exist_ok=True)
            (Path(command[-1]) / "bin" / "python").write_text("")
        out, code = "", 0
        if command[:3] == ["uv", "pip", "install"] and self.fail_install:
            out, code = "Resolved 3 packages\nerror: network is unreachable\n", 1
        if "--probe" in command:
            out = json.dumps(PROBE)
        return type("Done", (), {"returncode": code, "stdout": out, "stderr": ""})()


@pytest.fixture
def torch_env(tmp_path, monkeypatch):
    module = load_script("get_torch_env")
    fake = FakeRun()
    monkeypatch.setattr(module.subprocess, "run", fake)
    constraints = tmp_path / "torch-constraints.txt"
    constraints.write_text(CONSTRAINTS)
    return module, fake, constraints, tmp_path / "env"


def test_torch_env_creates_a_python_312_venv_and_installs_under_the_constraints_file(torch_env, monkeypatch):
    module, fake, constraints, dest = torch_env
    monkeypatch.setattr(sys, "platform", "darwin")
    assert module.main([str(dest), "--constraints", str(constraints)]) == 0
    venv, install = fake.calls[0]["command"], fake.calls[1]["command"]
    assert venv == ["uv", "venv", "--python", "3.12", str(dest / ".venv")]
    assert install[:3] == ["uv", "pip", "install"] and "-c" in install
    assert install[install.index("-c") + 1] == str(constraints)
    assert {"torch", "torchao", "numpy"} <= set(install)
    assert "--extra-index-url" not in install


def test_torch_env_adds_the_cpu_index_on_linux_only(torch_env, monkeypatch):
    module, fake, constraints, dest = torch_env
    monkeypatch.setattr(sys, "platform", "linux")
    assert module.main([str(dest), "--constraints", str(constraints)]) == 0
    install = fake.calls[1]["command"]
    assert install[install.index("--extra-index-url") + 1] == "https://download.pytorch.org/whl/cpu"


def test_torch_env_children_get_four_variables_and_no_others(torch_env, monkeypatch):
    module, fake, constraints, dest = torch_env
    monkeypatch.setenv("SECRET_TOKEN", "do-not-pass")
    assert module.main([str(dest), "--constraints", str(constraints)]) == 0
    for call in fake.calls:
        assert set(call["env"]) <= {"HOME", "PATH", "TERM", "LANG"}


def test_torch_env_writes_ready_with_versions_engine_and_the_constraints_hash(torch_env, capsys):
    module, fake, constraints, dest = torch_env
    assert module.main([str(dest), "--constraints", str(constraints)]) == 0
    ready = json.loads((dest / ".ready").read_text())
    assert ready["versions"] == PROBE["versions"] and ready["engine"] == "onednn"
    assert ready["constraints_sha256"] == hashlib.sha256(CONSTRAINTS.encode()).hexdigest()
    assert "torch 2.16.0  torchao 0.18.0" in capsys.readouterr().out


def test_torch_env_second_run_with_the_same_constraints_does_nothing(torch_env, capsys):
    module, fake, constraints, dest = torch_env
    assert module.main([str(dest), "--constraints", str(constraints)]) == 0
    before = len(fake.calls)
    capsys.readouterr()
    assert module.main([str(dest), "--constraints", str(constraints)]) == 0
    assert len(fake.calls) == before
    assert "already in place" in capsys.readouterr().out


def test_torch_env_rebuilds_when_the_constraints_file_changes(torch_env):
    module, fake, constraints, dest = torch_env
    assert module.main([str(dest), "--constraints", str(constraints)]) == 0
    before = len(fake.calls)
    constraints.write_text(CONSTRAINTS.replace("2.16.0", "2.15.0"))
    assert module.main([str(dest), "--constraints", str(constraints)]) == 0
    assert len(fake.calls) > before


def test_torch_env_failed_install_exits_2_with_the_last_line_and_no_ready_file(tmp_path, monkeypatch, capsys):
    module = load_script("get_torch_env")
    monkeypatch.setattr(module.subprocess, "run", FakeRun(fail_install=True))
    constraints = tmp_path / "c.txt"
    constraints.write_text(CONSTRAINTS)
    assert module.main([str(tmp_path / "env"), "--constraints", str(constraints)]) == 2
    assert "error: network is unreachable" in capsys.readouterr().err
    assert not (tmp_path / "env" / ".ready").exists()


def test_torch_env_packages_option_overrides_the_names_taken_from_the_constraints(torch_env):
    module, fake, constraints, dest = torch_env
    assert module.main([str(dest), "--constraints", str(constraints), "--packages", "torch", "numpy"]) == 0
    install = fake.calls[1]["command"]
    assert "torchao" not in install and "torch" in install


def test_torch_env_missing_constraints_file_exits_2(tmp_path, capsys):
    module = load_script("get_torch_env")
    assert module.main([str(tmp_path / "env"), "--constraints", str(tmp_path / "nope.txt")]) == 2
    assert "nope.txt" in capsys.readouterr().err


# ---- run/1 ---------------------------------------------------------------------------------------------------------

SHA_A, SHA_B, SHA_C = "a" * 64, "b" * 64, "c" * 64
TEST_IMAGES_SHA = "346e55b948d973a97e58d2351dde16a484bd415d4595297633bb08f03db6a073"


def make_run(arm, seed=None, bits=2, **over):
    """A complete run record. `float` and `float-ft` runs carry no quantization fields."""
    quantized = arm in ("ptq", "ftptq", "qat")
    run = {
        "schema": "run/1", "arm": arm, "seed": seed,
        "bits": bits if quantized else None, "granularity": "per-axis-0" if quantized else None,
        "act_bits": 8 if quantized else None,
        "updates": 469 if seed is not None else 0, "examples": 60000 if seed is not None else 0,
        "batch": 128, "lr": 1e-4, "optimizer": "adam", "threads": 4,
        "data_order_sha256": (hashlib.sha256(f"order{seed}".encode()).hexdigest() if seed is not None else None),
        "start_weights_sha256": SHA_A,
        "trained_weights_sha256": SHA_B if seed is not None else SHA_A,
        "train_wall_s": 4.5 if seed is not None else None,
        "state": "converted" if quantized else "float",
        "packing_format": "unpacked_to_int8" if quantized else None,
        "prepared_layers": [[7, "FakeQuantizedLinear"], [9, "FakeQuantizedLinear"]] if arm == "qat" else [],
        "test_images_sha256": TEST_IMAGES_SHA, "prediction_count": 10000,
        "runtime": {"torch": "2.16.0", "torchao": "0.18.0", "engine": "onednn"},
    }
    run.update(over)
    return run


def test_a_complete_run_record_validates_for_every_arm():
    from quantkit.schemas import validate
    for arm, seed in (("float", None), ("ptq", None), ("float-ft", 1), ("ftptq", 1), ("qat", 1)):
        assert validate("run", make_run(arm, seed)) == [], arm


def test_a_run_record_with_a_missing_field_is_refused():
    from quantkit.schemas import validate
    run = make_run("qat", 1)
    del run["data_order_sha256"]
    assert any("data_order_sha256" in p for p in validate("run", run))


def test_a_run_record_with_an_unknown_arm_is_refused():
    from quantkit.schemas import validate
    assert validate("run", {**make_run("qat", 1), "arm": "distilled"})


def test_a_qat_run_without_a_seed_is_refused():
    from quantkit.schemas import validate
    assert validate("run", make_run("qat", None))
    assert validate("run", make_run("ptq", None)) == []


# ---- result/1: stats.mean, train_wall_s, loss ------------------------------------------------------------------------

def _record(**over):
    from quantkit.results import make_record
    record = make_record("0" * 64, "w2/qat-seed1", "w2a8-qat", "accuracy", 0.89, "fraction", evidence="simulated")
    record.update(over)
    return record


def test_an_old_stats_object_without_mean_still_validates():
    from quantkit.schemas import validate
    stats = {"n": 5, "median": 1.0, "p95": 2.0, "min": 0.5, "max": 3.0, "stdev": 0.1}
    assert validate("result", _record(stats=stats, metric="latency_ms", unit="ms", evidence="measured")) == []


def test_make_record_keeps_a_given_mean_and_leaves_older_writers_stats_alone():
    from quantkit.results import make_record
    stats = {"n": 5, "median": 1.0, "p95": 2.0, "min": 0.5, "max": 3.0, "stdev": 0.1}
    assert "mean" not in make_record("0" * 64, "a", "fp32", "latency_ms", 1.0, "ms", stats=dict(stats))["stats"]
    assert make_record("0" * 64, "a", "fp32", "latency_ms", 1.0, "ms", stats={**stats, "mean": 1.4})["stats"]["mean"] == 1.4


def test_train_wall_s_and_loss_are_metrics_with_their_units():
    from quantkit.schemas import validate
    assert validate("result", _record(metric="train_wall_s", unit="s", evidence="measured")) == []
    assert validate("result", _record(metric="loss", unit="nats", evidence="supplied-trace")) == []


def test_loss_with_any_evidence_but_supplied_trace_is_refused():
    from quantkit.schemas import validate
    for evidence in ("measured", "simulated", "estimated"):
        assert validate("result", _record(metric="loss", unit="nats", evidence=evidence)), evidence


def test_a_simulated_record_still_cannot_carry_a_speed_metric():
    from quantkit.schemas import validate
    assert validate("result", _record(metric="latency_ms", unit="ms", evidence="simulated"))


# ---- fixtures: a work folder with planted run folders ---------------------------------------------------------------

LABELS = np.arange(10000, dtype=np.int64) % 10


@pytest.fixture
def in_m10(labs_root, monkeypatch):
    (labs_root / "m10").mkdir()
    monkeypatch.chdir(labs_root)
    monkeypatch.setattr("quantkit.cli._quality_data",
                        lambda root, module, split="test": (["c"] * 10, None, LABELS, 4))
    assert main(["manifest", "init", "--module", "m10", "--model", "classifier", "--data", "fashion-mnist",
                 "--runtime", "numpy", "--device-class", "cpu", "--threads", "4", "--device-id", "test"]) == 0
    return labs_root


def runs_dir(root, width=2):
    return root / "m10" / "work" / "runs" / f"w{width}"


def plant(root, name, run, wrong, width=2):
    """Write <runs>/<name>/run.json and a pred.npy that is wrong on exactly `wrong` of the 10,000 images."""
    folder = runs_dir(root, width) / name
    folder.mkdir(parents=True, exist_ok=True)
    pred = LABELS.copy()
    pred[:wrong] = (pred[:wrong] + 1) % 10
    np.save(folder / "pred.npy", pred.astype(np.int8))
    (folder / "run.json").write_text(json.dumps(run))
    return folder


def plant_width(root, width=2, seeds=(1, 2), wrong=None):
    """Float, A, and for every seed float-ft, B and C. `wrong` maps an arm to a function of the seed."""
    wrong = {"float": lambda s: 1000, "ptq": lambda s: 2300, "float-ft": lambda s: 1000,
             "ftptq": lambda s: 2400 + 100 * s, "qat": lambda s: 1050 + 5 * s, **(wrong or {})}
    plant(root, "float", make_run("float"), wrong["float"](None), width)
    plant(root, "ptq", make_run("ptq", bits=width), wrong["ptq"](None), width)
    for seed in seeds:
        for arm in ("float-ft", "ftptq", "qat"):
            plant(root, f"{arm}-seed{seed}", make_run(arm, seed, bits=width), wrong[arm](seed), width)


def results(root):
    path = root / "m10" / "work" / "results.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []


def quality_runs(width=2):
    return main(["measure", "quality", "--runs", f"m10/work/runs/w{width}", "--module", "m10"])


# ---- qk measure quality --runs --------------------------------------------------------------------------------------

def test_quality_runs_scores_planted_predictions_and_prints_one_row_per_arm(in_m10, capsys):
    plant_width(in_m10)
    capsys.readouterr()
    assert quality_runs() == 0
    out = capsys.readouterr().out
    rows = {line.split()[0]: line.split() for line in out.splitlines() if line.startswith("  ") and "mean" not in line}
    assert "0.9000" in out and "0.7700" in out                      # float, and A (2,300 wrong of 10,000)
    b_row = next(line for line in out.splitlines() if "w2a8-ftptq" in line)
    assert "0.7450" in b_row and "0.7500" in b_row and "0.7400" in b_row and " 2" in b_row   # mean, max, min, n
    assert "simulated" in out and rows is not None


def test_quality_runs_records_accuracy_per_run_with_the_right_evidence_and_slices(in_m10):
    plant_width(in_m10)
    assert quality_runs() == 0
    acc = [r for r in results(in_m10) if r["metric"] == "accuracy"]
    got = {(r["artifact"]["precision"], r["slice"]): r for r in acc}
    assert got[("w2a8-qat", "width:2/seed:1")]["value"] == pytest.approx(1 - 0.1055)
    assert got[("w2a8-qat", "width:2/seed:1")]["evidence"] == "simulated"
    assert got[("w2a8-ptq", "width:2")]["evidence"] == "simulated"
    assert got[("fp32", "width:2")]["evidence"] == "measured"
    assert got[("fp32-ft", "width:2/seed:2")]["evidence"] == "measured"
    assert "int8 container" in got[("w2a8-qat", "width:2/seed:1")]["note"]
    assert len(acc) == 2 + 3 * 2


def test_quality_runs_records_one_train_wall_s_per_trained_run_as_measured(in_m10):
    plant_width(in_m10)
    assert quality_runs() == 0
    wall = [r for r in results(in_m10) if r["metric"] == "train_wall_s"]
    assert sorted((r["artifact"]["precision"], r["slice"]) for r in wall) == [
        ("fp32-ft", "width:2/seed:1"), ("fp32-ft", "width:2/seed:2"),
        ("w2a8-qat", "width:2/seed:1"), ("w2a8-qat", "width:2/seed:2")]
    assert {r["evidence"] for r in wall} == {"measured"} and {r["unit"] for r in wall} == {"s"}


def test_every_record_quality_runs_writes_validates_and_none_is_a_simulated_speed(in_m10):
    from quantkit.schemas import validate
    plant_width(in_m10)
    assert quality_runs() == 0
    for r in results(in_m10):
        assert validate("result", r) == []
        assert not (r["evidence"] == "simulated" and r["metric"].endswith("_ms"))


def test_unmatched_arms_exit_1_name_the_first_difference_and_write_nothing(in_m10, capsys):
    plant_width(in_m10)
    plant(in_m10, "qat-seed2", make_run("qat", 2, updates=100), 1050)
    capsys.readouterr()
    assert quality_runs() == 1
    out = capsys.readouterr()
    assert "arms are not matched: ftptq seed 2 has 469 updates, qat seed 2 has 100" in out.out + out.err
    assert results(in_m10) == []


def test_arms_with_different_batch_order_are_not_matched(in_m10, capsys):
    plant_width(in_m10)
    plant(in_m10, "qat-seed1", make_run("qat", 1, data_order_sha256=SHA_C), 1050)
    assert quality_runs() == 1
    out = capsys.readouterr()
    assert "ftptq seed 1 and qat seed 1 do not see the same batches in the same order" in out.out + out.err


def test_arms_that_start_from_different_weights_are_not_matched(in_m10, capsys):
    plant_width(in_m10)
    plant(in_m10, "ptq", make_run("ptq", start_weights_sha256=SHA_C), 2300)
    assert quality_runs() == 1
    out = capsys.readouterr()
    assert "start weights" in out.out + out.err and results(in_m10) == []


def test_a_prepared_run_is_refused_with_exit_1(in_m10, capsys):
    plant_width(in_m10)
    plant(in_m10, "qat-seed1", make_run("qat", 1, state="prepared"), 1050)
    assert quality_runs() == 1
    out = capsys.readouterr()
    assert "prepared" in out.out + out.err and results(in_m10) == []


def test_a_short_prediction_file_exits_2(in_m10):
    plant_width(in_m10)
    folder = runs_dir(in_m10) / "ptq"
    np.save(folder / "pred.npy", LABELS[:9000].astype(np.int8))
    assert quality_runs() == 2
    assert results(in_m10) == []


def test_predictions_for_other_test_images_exit_2(in_m10):
    plant_width(in_m10)
    plant(in_m10, "ptq", make_run("ptq", test_images_sha256=SHA_C), 2300)
    assert quality_runs() == 2


def test_quality_runs_on_an_empty_folder_exits_2(in_m10):
    runs_dir(in_m10).mkdir(parents=True)
    assert quality_runs() == 2


def test_quality_without_an_artifact_or_runs_still_exits_2(in_m10, capsys):
    assert main(["measure", "quality", "--module", "m10"]) == 2


# ---- qk compare --arms ----------------------------------------------------------------------------------------------

def compare_arms():
    return main(["compare", "--arms", "m10/work/runs", "--module", "m10"])


@pytest.fixture
def three_widths(in_m10):
    plant_width(in_m10, 2, seeds=(1, 2, 3))
    plant_width(in_m10, 3, seeds=(1, 2, 3),
                wrong={"ptq": lambda s: 1150, "ftptq": lambda s: 1050 + 50 * s, "qat": lambda s: 1000 + 5 * s})
    plant_width(in_m10, 4, seeds=(1, 2, 3),
                wrong={"ptq": lambda s: 1073, "ftptq": lambda s: 1000 + 2 * s, "qat": lambda s: 1000 + s})
    for width in (2, 3, 4):
        assert quality_runs(width) == 0
    return in_m10


def comparison(root):
    return json.loads((root / "m10" / "work" / "report" / "comparison.json").read_text())


def test_compare_arms_writes_fifteen_rows_for_three_widths_and_five_arms(three_widths):
    assert compare_arms() == 0
    rows = comparison(three_widths)["rows"]
    assert len(rows) == 15
    assert {(r["width"], r["arm"]) for r in rows} == {(w, a) for w in (2, 3, 4)
                                                      for a in ("float", "float-ft", "ptq", "ftptq", "qat")}
    c2 = next(r for r in rows if (r["width"], r["arm"]) == (2, "qat"))
    assert c2["stats"]["n"] == 3 and c2["stats"]["min"] <= c2["stats"]["mean"] <= c2["stats"]["max"]
    assert c2["precision"] == "w2a8-qat"


def test_compare_arms_keeps_simulated_and_measured_marked(three_widths):
    assert compare_arms() == 0
    rows = comparison(three_widths)["rows"]
    assert {r["evidence"] for r in rows if r["arm"] in ("ptq", "ftptq", "qat")} == {"simulated"}
    assert {r["evidence"] for r in rows if r["arm"] in ("float", "float-ft")} == {"measured"}


def test_compare_arms_prints_the_margin_as_the_smallest_c_run_minus_the_largest_a_or_b_run(three_widths, capsys):
    capsys.readouterr()
    assert compare_arms() == 0
    out = capsys.readouterr().out
    # width 2: C runs wrong 1055, 1060, 1065 -> smallest 0.8935; B runs wrong 2500..2700 -> largest 0.7500; A 0.7700
    assert "C - max(A, B)  +0.1235" in out
    assert "C mean - float  -0.0060" in out


def test_compare_arms_states_whether_the_ranges_overlap_as_a_fact_not_a_verdict(three_widths, capsys):
    capsys.readouterr()
    assert compare_arms() == 0
    out = capsys.readouterr().out
    assert out.count("A and B: ranges overlap") + out.count("A and B: ranges do not overlap") == 3
    assert out.count("A and B: ranges overlap") == 1        # width 3 only: A 0.8850 lies inside B's 0.8800..0.8900
    assert "better" not in out and "worse" not in out


def test_compare_arms_with_one_seed_prints_no_spread_instead_of_a_range(in_m10, capsys):
    plant_width(in_m10, 2, seeds=(1,))
    assert quality_runs(2) == 0
    capsys.readouterr()
    assert compare_arms() == 0
    assert "n 1: no spread" in capsys.readouterr().out


def test_compare_arms_without_accuracy_records_exits_2(in_m10):
    runs_dir(in_m10).mkdir(parents=True)
    assert compare_arms() == 2


def test_compare_arms_a_rerun_replaces_the_earlier_record_of_the_same_run(three_widths):
    assert quality_runs(2) == 0
    assert compare_arms() == 0
    assert next(r for r in comparison(three_widths)["rows"] if (r["width"], r["arm"]) == (2, "qat"))["stats"]["n"] == 3


# ---- qk arms run / qk arms speed (the torch side is a stub) ----------------------------------------------------------

READY = {"versions": {"torch": "2.16.0", "torchao": "0.18.0", "numpy": "2.5.5"}, "engine": "onednn",
         "platform": "macOS-arm64", "constraints_sha256": "0" * 64}


def fake_torch_env(root):
    """`.cache/torchao-0.18.0` whose python is a script that runs the kit's own Python."""
    env = root / ".cache" / "torchao-0.18.0"
    (env / ".venv" / "bin").mkdir(parents=True)
    python = env / ".venv" / "bin" / "python"
    python.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    python.chmod(python.stat().st_mode | stat.S_IEXEC)
    (env / ".ready").write_text(json.dumps(READY))


STUB_RUN = '''
import argparse, json, os, sys
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument("--recipe"); p.add_argument("--bits"); p.add_argument("--seeds"); p.add_argument("--out")
a = p.parse_args()
Path("stub-call.json").write_text(json.dumps({"argv": sys.argv[1:], "isolated": sys.flags.isolated,
                                              "env": sorted(os.environ)}))
if os.path.exists("stub-fail"):
    print("convert failed: AssertionError: ATEN target only supports 4-bit")
    sys.exit(2)
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
(out / "written-by-stub").write_text(a.seeds)
print("stub run done")
'''


@pytest.fixture
def arms_env(in_m10):
    fake_torch_env(in_m10)
    (in_m10 / "m10" / "run_arms.py").write_text(STUB_RUN)
    (in_m10 / "recipe.py").write_text("# recipe\n")
    return in_m10


def arms_run(*extra, bits="2", seeds="1,2"):
    return main(["arms", "run", "--recipe", "recipe.py", "--bits", bits, "--seeds", seeds, "--module", "m10", *extra])


def test_arms_run_calls_the_runner_with_the_torch_python_isolated_and_the_width_folder(arms_env, capsys):
    assert arms_run() == 0
    call = json.loads((arms_env / "stub-call.json").read_text())
    assert call["isolated"] == 1
    argv = call["argv"]
    assert argv[argv.index("--bits") + 1] == "2" and argv[argv.index("--seeds") + 1] == "1,2"
    assert argv[argv.index("--out") + 1].endswith("m10/work/runs/w2")
    assert Path(argv[argv.index("--recipe") + 1]).name == "recipe.py"
    assert (arms_env / "m10" / "work" / "runs" / "w2" / "written-by-stub").read_text() == "1,2"
    assert "stub run done" in capsys.readouterr().out


def test_arms_run_gives_the_runner_four_variables_and_no_others(arms_env, monkeypatch):
    monkeypatch.setenv("SECRET_TOKEN", "do-not-pass")
    assert arms_run() == 0
    names = set(json.loads((arms_env / "stub-call.json").read_text())["env"])
    assert "SECRET_TOKEN" not in names and names <= {"HOME", "PATH", "TERM", "LANG", "__CF_USER_TEXT_ENCODING", "PWD", "SHLVL", "_"}   # the last three: the sh wrapper


def test_arms_run_without_the_environment_exits_2_with_the_setup_hint(in_m10, capsys):
    (in_m10 / "recipe.py").write_text("")
    assert arms_run() == 2
    assert "run bash m10/setup.sh first" in capsys.readouterr().err


def test_arms_run_passes_exit_2_and_the_convert_failed_line_through(arms_env, capsys):
    (arms_env / "stub-fail").write_text("")
    assert arms_run() == 2
    assert "convert failed: AssertionError: ATEN target only supports 4-bit" in capsys.readouterr().out


def test_a_failed_arms_run_leaves_an_existing_run_folder_unchanged(arms_env):
    assert arms_run() == 0
    marker = arms_env / "m10" / "work" / "runs" / "w2" / "written-by-stub"
    before = marker.read_text()
    (arms_env / "stub-fail").write_text("")
    assert arms_run(seeds="5") == 2
    assert marker.read_text() == before


def test_arms_run_refuses_a_width_the_lab_does_not_use(arms_env):
    assert arms_run(bits="5") == 2


def test_arms_run_refuses_seeds_that_are_not_whole_numbers(arms_env):
    assert arms_run(seeds="1,x") == 2
    assert not (arms_env / "stub-call.json").exists()


def test_arms_run_refuses_a_missing_recipe_file(arms_env):
    assert main(["arms", "run", "--recipe", "nope.py", "--bits", "2", "--seeds", "1", "--module", "m10"]) == 2
    assert not (arms_env / "stub-call.json").exists()


STATS_F = {"n": 200, "median": 0.080, "p95": 0.09, "min": 0.07, "max": 0.2, "stdev": 0.01, "mean": 0.082}
STATS_Q = {"n": 200, "median": 0.230, "p95": 0.25, "min": 0.21, "max": 0.4, "stdev": 0.02, "mean": 0.233}
STUB_SPEED = '''
import argparse, json, sys
from pathlib import Path
p = argparse.ArgumentParser()
for name in ("--runs", "--seed", "--threads", "--warmup", "--repetitions"):
    p.add_argument(name)
a = p.parse_args()
Path("stub-speed-call.json").write_text(json.dumps(sys.argv[1:]))
print("top operators: aten::addmm, torchao::dequantize_affine")
print("RESULT " + json.dumps({"float": %s, "converted": %s, "operators": ["aten::addmm"]}))
''' % (json.dumps(STATS_F), json.dumps(STATS_Q))


@pytest.fixture
def speed_env(arms_env):
    (arms_env / "m10" / "speed.py").write_text(STUB_SPEED)
    plant_width(arms_env, 2, seeds=(1,))
    return arms_env


def arms_speed(threads="1"):
    return main(["arms", "speed", "m10/work/runs/w2", "--threads", threads, "--module", "m10"])


def test_arms_speed_appends_two_measured_latency_records_with_the_thread_count_in_the_note(speed_env, capsys):
    assert arms_speed("1") == 0
    rows = [r for r in results(speed_env) if r["metric"] == "latency_ms"]
    assert [r["artifact"]["precision"] for r in rows] == ["fp32", "w2a8-qat"]
    assert {r["evidence"] for r in rows} == {"measured"} and {r["unit"] for r in rows} == {"ms"}
    assert rows[0]["value"] == 0.080 and rows[1]["value"] == 0.230
    assert rows[1]["stats"]["n"] == 200 and rows[1]["stats"]["mean"] == 0.233
    assert "batch 1, threads 1, int8 container, float matmul" in rows[1]["note"]
    assert "threads 1" in rows[0]["note"] and "int8 container" not in rows[0]["note"]
    assert "top operators" in capsys.readouterr().out


def test_arms_speed_records_validate_against_the_result_schema(speed_env):
    from quantkit.schemas import validate
    assert arms_speed() == 0
    for r in results(speed_env):
        assert validate("result", r) == []


def test_arms_speed_passes_the_protocol_warmup_and_repetitions_and_leaves_the_manifest_alone(speed_env):
    manifest = (speed_env / "m10" / "work" / "manifest.json").read_bytes()
    assert arms_speed("1") == 0
    argv = json.loads((speed_env / "stub-speed-call.json").read_text())
    assert argv[argv.index("--threads") + 1] == "1" and argv[argv.index("--warmup") + 1] == "20"
    assert argv[argv.index("--repetitions") + 1] == "200"
    assert (speed_env / "m10" / "work" / "manifest.json").read_bytes() == manifest


def test_arms_speed_refuses_a_prepared_run_and_writes_no_record(speed_env, capsys):
    plant(speed_env, "qat-seed1", make_run("qat", 1, state="prepared"), 1050)
    before = len(results(speed_env))
    assert arms_speed() == 2
    assert "a fake-quantized model is not a deployable artifact" in capsys.readouterr().err
    assert len(results(speed_env)) == before and not (speed_env / "stub-speed-call.json").exists()


def test_arms_speed_without_the_environment_exits_2(in_m10, capsys):
    plant_width(in_m10, 2, seeds=(1,))
    assert arms_speed() == 2
    assert "run bash m10/setup.sh first" in capsys.readouterr().err


def test_arms_speed_without_a_converted_run_exits_2(speed_env):
    import shutil
    shutil.rmtree(runs_dir(speed_env) / "qat-seed1")
    assert arms_speed() == 2


# ---- qk measure size on a .pt file ---------------------------------------------------------------------------------

def test_measure_size_of_a_pt_file_records_its_bytes_and_takes_the_precision_from_run_json(in_m10, capsys):
    folder = plant(in_m10, "qat-seed1", make_run("qat", 1), 1050)
    (folder / "model.pt").write_bytes(b"x" * 1234)
    assert main(["measure", "size", "m10/work/runs/w2/qat-seed1/model.pt", "--module", "m10"]) == 0
    assert "1234" in capsys.readouterr().out
    record = results(in_m10)[-1]
    assert (record["metric"], record["value"], record["unit"]) == ("file_bytes", 1234, "bytes")
    assert record["artifact"]["precision"] == "w2a8-qat" and record["artifact"]["name"] == "w2/qat-seed1/model.pt"
    assert record["evidence"] == "measured"


def test_measure_size_of_the_float_pt_file_is_labelled_fp32(in_m10):
    folder = plant(in_m10, "float", make_run("float"), 1000)
    (folder / "model.pt").write_bytes(b"y" * 99)
    assert main(["measure", "size", str(folder / "model.pt"), "--module", "m10"]) == 0
    assert results(in_m10)[-1]["artifact"]["precision"] == "fp32"


def test_measure_size_of_a_pt_file_without_a_run_json_nearby_exits_2(in_m10, tmp_path):
    (tmp_path / "model.pt").write_bytes(b"z")
    assert main(["measure", "size", str(tmp_path / "model.pt"), "--module", "m10"]) == 2


def test_measure_size_of_a_pt_file_does_not_import_torch(in_m10):
    folder = plant(in_m10, "float", make_run("float"), 1000)
    (folder / "model.pt").write_bytes(b"y")
    assert main(["measure", "size", str(folder / "model.pt"), "--module", "m10"]) == 0
    assert "torch" not in sys.modules


def test_measure_size_of_an_onnx_file_still_needs_a_precision(in_m10, tiny_onnx):
    assert main(["measure", "size", str(tiny_onnx), "--module", "m10"]) == 2
    assert main(["measure", "size", str(tiny_onnx), "--module", "m10", "--precision", "fp32"]) == 0


# ---- the torchao runtime in the manifest ---------------------------------------------------------------------------

def test_manifest_init_torchao_reads_versions_engine_and_platform_from_ready(labs_root, monkeypatch):
    (labs_root / "m10").mkdir()
    monkeypatch.chdir(labs_root)
    fake_torch_env(labs_root)
    assert main(["manifest", "init", "--module", "m10", "--model", "classifier", "--data", "fashion-mnist",
                 "--runtime", "torchao", "--device-class", "cpu", "--threads", "4"]) == 0
    runtime = json.loads((labs_root / "m10" / "work" / "manifest.json").read_text())["runtime"]
    assert runtime["name"] == "torchao" and runtime["version"] == "0.18.0" and runtime["provider"] == "onednn"
    assert runtime["packages"] == {"torch": "2.16.0", "numpy": "2.5.5"}
    assert "torch" not in sys.modules


def test_manifest_init_torchao_without_ready_exits_2_with_the_setup_hint(labs_root, monkeypatch, capsys):
    (labs_root / "m10").mkdir()
    monkeypatch.chdir(labs_root)
    assert main(["manifest", "init", "--module", "m10", "--model", "classifier", "--data", "fashion-mnist",
                 "--runtime", "torchao"]) == 2
    assert "run bash m10/setup.sh first" in capsys.readouterr().err


def test_other_runtimes_write_packages_as_null(in_m10):
    runtime = json.loads((in_m10 / "m10" / "work" / "manifest.json").read_text())["runtime"]
    assert runtime["packages"] is None


def test_the_manifest_schema_accepts_an_older_runtime_without_packages():
    from quantkit.schemas import validate
    manifest = {"schema": "manifest/1", "module": "m1", "created": "x",
                "model": {"key": "k", "repo": "r", "revision": "0" * 40, "parameters": None},
                "data": {"key": "d", "revision": None, "calibration": None, "tuning": None, "test": None},
                "runtime": {"name": "numpy", "version": "2", "provider": None},
                "device": {"id": "i", "class": "cpu", "cpu": "c", "cores": 1, "ram_bytes": 1, "accelerator": None,
                           "os": "o"},
                "protocol": {"threads": 1, "batch": 1, "sequence_lengths": None, "warmup": 0, "repetitions": 1,
                             "seed": 451}}
    assert validate("manifest", manifest) == []


# ---- predictions, precision labels and qk check m10 -------------------------------------------------------------------

def test_the_m10_steps_exist_three_required_and_one_optional():
    from quantkit.predictions import STEPS, steps_for
    assert steps_for("m10") == ["m10-three-arms", "m10-width", "m10-speed"]
    assert STEPS["m10-nf4"]["optional"] is True and STEPS["m10-nf4"]["module"] == "m10"
    for step in ("m10-three-arms", "m10-width", "m10-speed", "m10-nf4"):
        assert STEPS[step]["question"].endswith("?")
    assert "fine-tuning before PTQ (arm B) beat plain PTQ (arm A)" in STEPS["m10-three-arms"]["question"]


def test_the_new_precision_labels_are_known():
    for width in (2, 3, 4):
        for arm in ("ptq", "ftptq", "qat"):
            assert f"w{width}a8-{arm}" in PRECISIONS
    assert "fp32-ft" in PRECISIONS and "nf4" in PRECISIONS


NOTE = """# QAT note

## Question
Does QAT recover the 2-bit loss?

## Arms and settings
Three matched arms, 469 updates, batch 128, Adam 1e-4, seeds 1 to 5.

## Results
See comparison.json.

## The control
B got the same training without fake quantizers.

## Speed and size
Slower at batch 1; smaller on disk.

## Recommendation
QAT for the 2-bit build; plain PTQ at 4 bits.
"""

SEEDS5 = (1, 2, 3, 4, 5)


@pytest.fixture
def full_m10(arms_env):
    (arms_env / "m10" / "speed.py").write_text(STUB_SPEED)
    for width in (2, 3, 4):
        plant_width(arms_env, width, seeds=SEEDS5)
        assert quality_runs(width) == 0
    assert main(["arms", "speed", "m10/work/runs/w2", "--threads", "1", "--module", "m10"]) == 0
    for name in ("float", "qat-seed1"):
        (runs_dir(arms_env) / name / "model.pt").write_bytes(b"x" * (800 if name == "float" else 300))
        assert main(["measure", "size", str(runs_dir(arms_env) / name / "model.pt"), "--module", "m10"]) == 0
    assert compare_arms() == 0
    (arms_env / "m10" / "work" / "report" / "qat-note.md").write_text(NOTE)
    for step in ("m10-three-arms", "m10-width", "m10-speed"):
        assert main(["predict", step, "--answer", "C highest"]) == 0
        assert main(["predict", step, "--observed", "C highest"]) == 0
    return arms_env


def check_m10():
    return main(["check", "m10"])


def test_check_m10_passes_with_everything_in_place(full_m10, capsys):
    capsys.readouterr()
    assert check_m10() == 0
    assert "PASS" in capsys.readouterr().out


def test_check_m10_wants_the_three_core_predictions_observed(full_m10, capsys):
    path = full_m10 / "m10" / "work" / "predictions.jsonl"
    path.write_text("".join(l + "\n" for l in path.read_text().splitlines() if "m10-speed" not in l))
    assert check_m10() == 1
    assert "m10-speed" in capsys.readouterr().out


def test_check_m10_wants_the_note_with_six_headings_and_a_recommendation(full_m10, capsys):
    note = full_m10 / "m10" / "work" / "report" / "qat-note.md"
    note.write_text(NOTE.replace("## The control\nB got the same training without fake quantizers.\n\n", ""))
    assert check_m10() == 1
    assert "The control" in capsys.readouterr().out
    note.write_text(NOTE.replace("QAT for the 2-bit build; plain PTQ at 4 bits.\n", ""))
    assert check_m10() == 1
    assert "Recommendation" in capsys.readouterr().out


@pytest.mark.parametrize("width", [2, 3, 4])
def test_check_m10_wants_matched_runs_for_every_width(full_m10, capsys, width):
    import shutil
    shutil.rmtree(runs_dir(full_m10, width) / "qat-seed5")
    assert check_m10() == 1
    out = capsys.readouterr().out
    assert f"w{width}" in out and "qat-seed5" in out


def test_check_m10_wants_the_speed_and_size_records(full_m10, capsys):
    path = full_m10 / "m10" / "work" / "results.jsonl"
    rows = [l for l in path.read_text().splitlines() if '"latency_ms"' not in l]
    path.write_text("".join(l + "\n" for l in rows))
    assert check_m10() == 1
    assert "latency_ms" in capsys.readouterr().out
    rows = [l for l in rows if '"file_bytes"' not in l]
    path.write_text("".join(l + "\n" for l in rows))
    assert check_m10() == 1
    assert "file_bytes" in capsys.readouterr().out


def test_check_m10_wants_the_comparison_with_fifteen_rows_all_quantized_ones_simulated(full_m10, capsys):
    path = full_m10 / "m10" / "work" / "report" / "comparison.json"
    doc = json.loads(path.read_text())
    doc["rows"] = doc["rows"][:-1]
    path.write_text(json.dumps(doc))
    assert check_m10() == 1
    assert "comparison.json" in capsys.readouterr().out
    path.unlink()
    assert check_m10() == 1


def test_check_m10_wants_train_wall_s_records(full_m10, capsys):
    path = full_m10 / "m10" / "work" / "results.jsonl"
    path.write_text("".join(l + "\n" for l in path.read_text().splitlines() if '"train_wall_s"' not in l))
    assert check_m10() == 1
    assert "train_wall_s" in capsys.readouterr().out


# ---- qk ref nf4 (optional 1) -----------------------------------------------------------------------------------------

PAPER = [-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635,
         -0.18477343022823334, -0.09105003625154495, 0.0, 0.07958029955625534, 0.16093020141124725,
         0.24611230194568634, 0.33791524171829224, 0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0]

NF4_SOLUTION = '''
from statistics import NormalDist
import numpy as np

def codebook(offset=0.9677083):
    nd = NormalDist()
    positive = [nd.inv_cdf(p) for p in np.linspace(offset, 0.5, 9)[:-1]]
    negative = [-nd.inv_cdf(p) for p in np.linspace(offset, 0.5, 8)[:-1]]
    values = np.array(sorted(positive + negative + [0.0]))
    return values / np.abs(values).max()
'''
NF4_SWAPPED = NF4_SOLUTION.replace("linspace(offset, 0.5, 9)", "linspace(offset, 0.5, 8)", 1).replace(
    "linspace(offset, 0.5, 8)[:-1]]\n    values", "linspace(offset, 0.5, 9)[:-1]]\n    values")


def tensor_file(path, seed=5, shape=(128, 128)):
    w = np.random.default_rng(seed).standard_normal(shape).astype(np.float32) * 0.02
    np.savez(path, W=w, meta=json.dumps({"layer": "model.layers.12.self_attn.q_proj.weight"}))
    return path


def test_the_reference_codebook_is_within_1e_6_of_the_papers_list_with_7_1_8_values():
    from quantkit.ref import nf4
    book = nf4.codebook()
    assert np.abs(book - np.array(PAPER)).max() < 1e-6
    assert ((book < 0).sum(), (book == 0).sum(), (book > 0).sum()) == (7, 1, 8)


def test_ref_nf4_prints_a_row_per_grid_and_records_simulated_weight_mse_and_sqnr(in_m10, tmp_path, capsys):
    path = tensor_file(tmp_path / "q.npz")
    capsys.readouterr()
    assert main(["ref", "nf4", str(path), "--module", "m10"]) == 0
    out = capsys.readouterr().out
    assert "0.500" in out and "0.127" in out and "layer12.q_proj" in out
    got = {(r["artifact"]["precision"], r["metric"]): r for r in results(in_m10) if r["slice"] == "block:64"}
    assert set(got) == {("nf4", "weight_mse"), ("nf4", "sqnr_db"), ("int4", "weight_mse"), ("int4", "sqnr_db")}
    assert {r["evidence"] for r in got.values()} == {"simulated"}
    assert got[("nf4", "weight_mse")]["value"] < got[("int4", "weight_mse")]["value"]
    assert got[("nf4", "sqnr_db")]["value"] > got[("int4", "sqnr_db")]["value"]


def test_ref_nf4_with_a_correct_learner_codebook_agrees_and_records(in_m10, tmp_path, capsys):
    mine = tmp_path / "nf4.py"
    mine.write_text(NF4_SOLUTION)
    capsys.readouterr()
    assert main(["ref", "nf4", str(tensor_file(tmp_path / "q.npz")), "--impl", str(mine), "--module", "m10"]) == 0
    out = capsys.readouterr().out
    assert "7 negative, 1 zero, 8 positive" in out and "your codebook matches the paper's list" in out
    assert len(results(in_m10)) == 4


def test_ref_nf4_with_the_eight_and_seven_swapped_exits_1_and_records_nothing(in_m10, tmp_path, capsys):
    mine = tmp_path / "nf4.py"
    mine.write_text(NF4_SWAPPED)
    assert main(["ref", "nf4", str(tensor_file(tmp_path / "q.npz")), "--impl", str(mine), "--module", "m10"]) == 1
    out = capsys.readouterr().out
    assert "does not match" in out and results(in_m10) == []


def test_ref_nf4_without_a_codebook_function_exits_2(in_m10, tmp_path):
    mine = tmp_path / "nf4.py"
    mine.write_text("x = 1\n")
    assert main(["ref", "nf4", str(tensor_file(tmp_path / "q.npz")), "--impl", str(mine), "--module", "m10"]) == 2


def test_ref_nf4_names_a_missing_array_and_exits_2(in_m10, tmp_path, capsys):
    np.savez(tmp_path / "q.npz", other=np.zeros(4))
    assert main(["ref", "nf4", str(tmp_path / "q.npz"), "--module", "m10"]) == 2
    assert "W" in capsys.readouterr().err


def test_ref_nf4_with_bitsandbytes_tensors_prints_their_error_beside_the_numpy_one(in_m10, tmp_path, capsys):
    path = tensor_file(tmp_path / "q.npz")
    from quantkit.ref import nf4
    w = np.load(path)["W"]
    single = nf4.quantize_nf4(w, nf4.codebook())
    double = single + np.float32(1e-4)
    np.savez(tmp_path / "bnb.npz", nf4=single, nf4_double=double,
             meta=json.dumps({"second_level_dtype": "uint8", "second_level_blocksize": 256, "bnb_version": "0.51.0"}))
    capsys.readouterr()
    assert main(["ref", "nf4", str(path), "--bnb", str(tmp_path / "bnb.npz"), "--module", "m10"]) == 0
    out = capsys.readouterr().out
    assert "bitsandbytes" in out and "uint8" in out and "blocks of 256" in out
    bnb = [r for r in results(in_m10) if r["slice"] == "block:64/bitsandbytes"]
    assert {r["metric"] for r in bnb} == {"weight_mse", "sqnr_db"}
    double = [r for r in results(in_m10) if r["slice"] == "block:64/bitsandbytes-double"]
    assert {r["metric"] for r in double} == {"weight_mse", "sqnr_db"}
    assert next(r for r in double if r["metric"] == "weight_mse")["value"] > \
        next(r for r in bnb if r["metric"] == "weight_mse")["value"]


# ---- qk ref merge (optional 2) ---------------------------------------------------------------------------------------

def merge(path, *ratios):
    return main(["ref", "merge", str(path), "--delta-ratio", *[str(r) for r in ratios], "--module", "m10"])


def distance(rows, ratio, how):
    """How far the merged weight is from the exact sum, as a multiple of the update's own size."""
    update = next(r for r in rows if r["slice"] == f"delta:{ratio}" and r["artifact"]["precision"] == "update")
    err = next(r for r in rows if r["slice"] == f"delta:{ratio}" and r["artifact"]["precision"] == how)
    return err["value"] / update["value"]


def test_ref_merge_float_merge_is_exact_and_a_small_update_does_not_survive_requantizing(in_m10, tmp_path):
    path = tensor_file(tmp_path / "q.npz")
    assert merge(path, 0.018, 0.1, 1) == 0
    rows = [r for r in results(in_m10) if r["metric"] == "weight_mse"]
    assert {r["evidence"] for r in rows} == {"simulated"}
    for ratio in (0.018, 0.1, 1):
        assert distance(rows, ratio, "nf4-merge-float") == 0.0
    assert distance(rows, 0.018, "nf4-merge-requantized") > 0.8        # no closer to the exact sum than the base is
    assert distance(rows, 1, "nf4-merge-requantized") < 0.5
    assert distance(rows, 0.018, "nf4-merge-requantized") > distance(rows, 1, "nf4-merge-requantized")


def test_ref_merge_prints_the_share_of_the_update_that_survives_for_each_ratio(in_m10, tmp_path, capsys):
    path = tensor_file(tmp_path / "q.npz")
    capsys.readouterr()
    assert merge(path, 0.018, 1) == 0
    out = capsys.readouterr().out
    assert out.count("requantized") >= 2 and "0.018" in out and "simulated" in out


def test_ref_merge_with_ratio_zero_leaves_the_stored_weights_unchanged(in_m10, tmp_path, capsys):
    path = tensor_file(tmp_path / "q.npz")
    capsys.readouterr()
    assert merge(path, 0) == 0
    assert "0 of 16384 stored weights changed" in capsys.readouterr().out


def test_ref_merge_is_the_same_every_time(in_m10, tmp_path):
    path = tensor_file(tmp_path / "q.npz")
    assert merge(path, 0.1) == 0 and merge(path, 0.1) == 0
    values = [r["value"] for r in results(in_m10) if r["artifact"]["precision"] == "nf4-merge-requantized"]
    assert values[0] == values[1]


def test_ref_merge_refuses_a_negative_ratio(in_m10, tmp_path):
    assert merge(tensor_file(tmp_path / "q.npz"), -1) == 2


# ---- qk compare --records with the loss metric ------------------------------------------------------------------------

def test_compare_records_joins_supplied_loss_records_and_keeps_their_evidence(in_m10, tmp_path, capsys):
    from quantkit.results import make_record
    folder = tmp_path / "trace"
    folder.mkdir()
    manifest = folder / "manifest.json"
    manifest.write_text(json.dumps({"machine": "test"}))
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    lines = [make_record(digest, "qwen-q4", name, "loss", value, "nats", evidence="supplied-trace", slice="batch:1")
             for name, value in (("base", 2.346), ("adapter", 0.391), ("merged-4bit", 2.266))]
    (folder / "results.jsonl").write_text("".join(json.dumps(l) + "\n" for l in lines))
    capsys.readouterr()
    assert main(["compare", "--records", str(folder / "results.jsonl"), "--module", "m10"]) == 0
    out = capsys.readouterr().out
    assert "loss" in out and "supplied-trace" in out and "2.266" in out
    doc = json.loads((in_m10 / "m10" / "work" / "report" / "comparison-supplied.json").read_text())
    assert {r["metric"] for r in doc["rows"]} == {"loss"}


# ---- cnn_weights.py -----------------------------------------------------------------------------------------------

def test_cnn_weights_writes_every_initializer_and_the_onnx_files_sha256(tmp_path, tiny_onnx, capsys):
    module = load_script("cnn_weights")
    out = tmp_path / "w.npz"
    assert module.main([str(tiny_onnx), str(out)]) == 0
    with np.load(out) as found:
        assert sorted(k for k in found.files if k != "meta") == ["q", "w"]
        assert found["w"].shape == (3, 4) and found["w"].dtype == np.float32
        meta = json.loads(str(found["meta"]))
    assert meta["onnx_sha256"] == hashlib.sha256(tiny_onnx.read_bytes()).hexdigest()
    assert meta["parameters"] == 17
    assert "17 parameters" in capsys.readouterr().out


def test_cnn_weights_does_not_rewrite_a_correct_file(tmp_path, tiny_onnx, capsys):
    module = load_script("cnn_weights")
    out = tmp_path / "w.npz"
    assert module.main([str(tiny_onnx), str(out)]) == 0
    stamp = out.stat().st_mtime_ns
    assert module.main([str(tiny_onnx), str(out)]) == 0
    assert out.stat().st_mtime_ns == stamp


def test_cnn_weights_missing_onnx_exits_2(tmp_path, capsys):
    module = load_script("cnn_weights")
    assert module.main([str(tmp_path / "nope.onnx"), str(tmp_path / "w.npz")]) == 2
    assert "nope.onnx" in capsys.readouterr().err


# ---- qk pins: the torch environments -----------------------------------------------------------------------------------

@pytest.fixture
def pinned_envs(labs_root, monkeypatch):
    pins = json.loads((labs_root / "pins.json").read_text())
    pins["tools"] = {}
    pins["environments"] = {
        "torchao": {"from": "m10", "path": ".cache/torchao-0.18.0", "constraints": "m10/torch-constraints.txt"},
        "qlora": {"from": "m10", "path": ".cache/qlora-0.51.0", "constraints": "m10/qlora-constraints.txt",
                  "optional": True}}
    (labs_root / "pins.json").write_text(json.dumps(pins))
    (labs_root / "m10").mkdir()
    (labs_root / "m10" / "torch-constraints.txt").write_text(CONSTRAINTS)
    (labs_root / "m10" / "qlora-constraints.txt").write_text("torch==2.15.0\nbitsandbytes==0.51.0\n")
    monkeypatch.chdir(labs_root)
    return labs_root


def test_pins_for_m10_prints_both_constraint_files_and_that_neither_environment_is_built_yet(pinned_envs, capsys):
    assert main(["pins", "--module", "m10"]) == 0
    out = capsys.readouterr().out
    assert "environment torchao: not built" in out and "run bash m10/setup.sh" in out
    assert "torch==2.16.0" in out and "torchao==0.18.0" in out and "bitsandbytes==0.51.0" in out
    assert "environment qlora (optional): not built" in out and "bash m10/get-qlora.sh" in out


def test_pins_for_m10_says_ready_with_the_versions_when_the_ready_file_exists(pinned_envs, capsys):
    fake_torch_env(pinned_envs)
    assert main(["pins", "--module", "m10"]) == 0
    out = capsys.readouterr().out
    assert "environment torchao: ready  torch 2.16.0  torchao 0.18.0  engine onednn" in out


def test_pins_without_a_module_or_for_an_earlier_module_do_not_print_environments(pinned_envs, capsys):
    assert main(["pins"]) == 0
    assert "environment" not in capsys.readouterr().out
    assert main(["pins", "--module", "m7"]) == 0
    assert "environment" not in capsys.readouterr().out


def test_arms_speed_does_not_echo_the_machine_readable_result_line(speed_env, capsys):
    assert arms_speed() == 0
    out = capsys.readouterr().out
    assert "RESULT" not in out and "top operators" in out


def test_torch_env_line_leaves_out_an_engine_torch_reports_as_none(torch_env, monkeypatch, capsys):
    module, fake, constraints, dest = torch_env
    monkeypatch.setitem(PROBE, "engine", "none")
    assert module.main([str(dest), "--constraints", str(constraints)]) == 0
    assert "engine" not in capsys.readouterr().out
