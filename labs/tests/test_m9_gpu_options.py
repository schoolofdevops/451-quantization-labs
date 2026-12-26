"""m9/whole_model.py gains `--device cpu|cuda` and `--calib invoice|wiki` (kit task K2). The defaults must keep the
lab's command and its recipe.json exactly as they were. No test needs torch, a GPU or a model file: the torch parts are
exercised with a stand-in object."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

LABS = Path(__file__).resolve().parents[1]


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, LABS / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def wm():
    return _load("m9/whole_model.py", "whole_model")


@pytest.fixture(scope="module")
def calibration():
    return _load("shared/data/calibration.py", "calibration")


def test_defaults_are_the_labs_command(wm):
    args = wm.parse_args(["--method", "gptq", "--samples", "32", "--out", "m9/work/gptq-inv32"])
    assert (args.device, args.calib, args.max_length, args.samples) == ("cpu", "invoice", 256, 32)


def test_the_new_options_have_closed_choices(wm):
    for bad in (["--device", "mps"], ["--calib", "faq"]):
        with pytest.raises(SystemExit):
            wm.parse_args(["--method", "rtn", "--out", "x", *bad])


def test_the_default_recipe_json_is_byte_identical_to_the_one_the_lab_wrote(wm):
    args = wm.parse_args(["--method", "gptq", "--samples", "32", "--out", "x"])
    today = {"method": "gptq", "samples": 32, "max_length": 256, "seed": 451, "dtype": "float32", "device": "cpu",
             "group_size": 128}
    assert json.dumps(wm.recipe_record(args), indent=2) == json.dumps(today, indent=2)


def test_the_cuda_and_wiki_options_are_recorded_in_the_recipe(wm):
    args = wm.parse_args(["--method", "awq", "--samples", "128", "--out", "x", "--device", "cuda", "--calib", "wiki"])
    record = wm.recipe_record(args)
    assert record["device"] == "cuda" and record["calib"] == "wiki"


def test_invoice_calibration_is_the_seed_9001_set_with_the_answer(wm, calibration):
    texts = wm.calibration_texts(calibration, "invoice", 7, None)
    assert texts == calibration.invoice_set(7, 9001, with_answer=True)


def test_wiki_calibration_is_the_seed_9002_draw_from_the_train_text(wm, calibration, tmp_path):
    text = tmp_path / "wiki.train.raw"
    text.write_text(" ".join(f"w{i}" for i in range(2000)))
    assert wm.calibration_texts(calibration, "wiki", 5, text) == calibration.wiki_set(text.read_text(), 5, 9002)


def test_wiki_calibration_without_the_text_file_says_which_command_fetches_it(wm, calibration, tmp_path):
    with pytest.raises(wm.SetupError, match="get_wikitext.py wiki.train.raw"):
        wm.calibration_texts(calibration, "wiki", 5, tmp_path / "missing.raw")


def test_cpu_hides_every_accelerator_and_cuda_does_not(wm):
    def fake(cuda):
        mps, acc = SimpleNamespace(is_available=lambda: True), SimpleNamespace(is_available=lambda: True)
        return SimpleNamespace(mps=mps, accelerator=acc, cuda=SimpleNamespace(is_available=lambda: cuda))
    cpu = fake(False)
    wm.select_device(cpu, "cpu")
    assert cpu.mps.is_available() is False and cpu.accelerator.is_available() is False
    gpu = fake(True)
    wm.select_device(gpu, "cuda")
    assert gpu.mps.is_available() is True and gpu.accelerator.is_available() is True


def test_cuda_refuses_without_cuda(wm):
    torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
    with pytest.raises(wm.SetupError, match="CUDA"):
        wm.select_device(torch, "cuda")


def test_peak_gpu_line_is_printed_only_for_cuda(wm):
    torch = SimpleNamespace(cuda=SimpleNamespace(max_memory_allocated=lambda: 123))
    assert wm.peak_gpu_line(torch, "cuda") == "PEAK_GPU_BYTES 123"
    assert wm.peak_gpu_line(torch, "cpu") is None
