"""Kit additions first used in module 11: the cache estimator (`qk estimate memory`), the llama.cpp command
builders and log parsers with cache flags, `qk measure cache`, `qk compare --memory` and `--cache-quality`,
`qk measure extraction --cache`, the `trace/1` schema with `qk trace run` and `qk trace read`, `qk measure needle`,
the new metrics and predictions, and `qk check m11`.

No test starts llama.cpp or reads a model file. The llama.cpp side is a stub program first on PATH that prints
log lines in the format the real build printed (excerpts in tests/fixtures/m11/, copied from the research probes),
and a stub server; the GGUF files are tiny files written here. Values in this file that look like measurements are
planted test data, never lab results.
"""

import hashlib
import importlib.util
import json
import os
import re
import stat
import sys
from pathlib import Path

import pytest

from quantkit.cli import PRECISIONS, main

LABS = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).parent / "fixtures" / "m11"
MIB = 1024 * 1024

import gguf
import numpy as np


def make_course_gguf(path, *, layers=24, kv_heads=2, heads=14, embedding=896, context=32768, key_length=None,
                     sliding_window=None):
    """A GGUF file with the course model's attention shape and one tiny tensor."""
    writer = gguf.GGUFWriter(str(path), "qwen2")
    writer.add_block_count(layers)
    writer.add_context_length(context)
    writer.add_embedding_length(embedding)
    writer.add_head_count(heads)
    writer.add_head_count_kv(kv_heads)
    writer.add_file_type(gguf.LlamaFileType.MOSTLY_Q8_0)
    writer.add_tokenizer_model("gpt2")
    writer.add_token_list(["a", "b", "c"])
    if key_length is not None:
        writer.add_key_length(key_length)
    if sliding_window is not None:
        writer.add_sliding_window(sliding_window)
    writer.add_tensor("blk.0.attn_norm.weight", np.ones(8, np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return Path(path)


QWEN_7B_CONFIG = {"hidden_size": 3584, "max_position_embeddings": 32768, "num_attention_heads": 28,
                  "num_hidden_layers": 28, "num_key_value_heads": 4, "sliding_window": 131072,
                  "use_sliding_window": False, "torch_dtype": "bfloat16"}


@pytest.fixture
def course_gguf(tmp_path):
    return make_course_gguf(tmp_path / "llm-q4_k_m.gguf")


# ---- task 1: the cache formula ---------------------------------------------------------------------------

def test_the_context_is_stored_in_cells_of_256():
    from quantkit.estimate import cells
    assert [cells(n) for n in (100, 512, 1000, 4096, 5000, 32768)] == [256, 512, 1024, 4096, 5120, 32768]


def test_bytes_per_token_of_the_course_model_for_f16_q8_0_and_q4_0():
    from quantkit.estimate import bytes_per_token
    assert bytes_per_token(24, 2, 64, "f16", "f16") == 12288
    assert bytes_per_token(24, 2, 64, "q8_0", "q8_0") == 6528
    assert bytes_per_token(24, 2, 64, "q4_0", "q4_0") == 3456


def test_bytes_per_token_of_the_7b_model_from_its_configuration():
    from quantkit.estimate import bytes_per_token
    assert bytes_per_token(28, 4, 128, "bf16", "bf16") == 57344


def test_k_and_v_are_summed_apart():
    from quantkit.estimate import bytes_per_token
    assert bytes_per_token(24, 2, 64, "q4_0", "f16") == 24 * 2 * 64 * (0.5625 + 2)
    assert bytes_per_token(24, 2, 64, "f16", "q4_0") == bytes_per_token(24, 2, 64, "q4_0", "f16")


def test_a_cache_type_that_is_not_in_the_table_is_refused():
    from quantkit.estimate import bytes_per_token
    from quantkit.pins import KitError
    with pytest.raises(KitError, match="q3_k"):
        bytes_per_token(24, 2, 64, "q3_k", "q3_k")


def test_cache_bytes_is_bytes_per_token_times_the_cells():
    from quantkit.estimate import cache_bytes
    assert cache_bytes(24, 2, 64, "f16", "f16", 4096) == 48 * MIB
    assert cache_bytes(24, 2, 64, "f16", "f16", 512) == 6 * MIB
    assert cache_bytes(24, 2, 64, "f16", "f16", 32768) == 384 * MIB
    assert cache_bytes(24, 2, 64, "f16", "f16", 5000) == 5120 * 12288          # 60 MiB, not 58.6


def test_the_shape_is_read_from_a_gguf_file(course_gguf):
    from quantkit.estimate import shape_of
    shape = shape_of(course_gguf)
    assert (shape["layers"], shape["kv_heads"], shape["heads"], shape["embedding"], shape["context"],
            shape["head_dim"]) == (24, 2, 14, 896, 32768, 64)


def test_a_key_length_in_the_file_wins_over_embedding_divided_by_heads(tmp_path):
    from quantkit.estimate import shape_of
    path = make_course_gguf(tmp_path / "llm.gguf", key_length=128)
    assert shape_of(path)["head_dim"] == 128


def test_the_shape_is_read_from_a_hugging_face_config(tmp_path):
    from quantkit.estimate import shape_of
    path = tmp_path / "config.json"
    path.write_text(json.dumps(QWEN_7B_CONFIG))
    shape = shape_of(path)
    assert (shape["layers"], shape["kv_heads"], shape["heads"], shape["embedding"], shape["head_dim"]) == (28, 4, 28, 3584, 128)


def test_a_gguf_with_a_sliding_window_is_refused_and_the_message_says_why(tmp_path):
    from quantkit.estimate import shape_of
    from quantkit.pins import KitError
    path = make_course_gguf(tmp_path / "swa.gguf", sliding_window=4096)
    with pytest.raises(KitError, match="every layer is full attention"):
        shape_of(path)


def test_a_config_with_use_sliding_window_true_is_refused(tmp_path):
    from quantkit.estimate import shape_of
    from quantkit.pins import KitError
    path = tmp_path / "config.json"
    path.write_text(json.dumps({**QWEN_7B_CONFIG, "use_sliding_window": True}))
    with pytest.raises(KitError, match="every layer is full attention"):
        shape_of(path)


def test_the_learner_estimator_is_compared_on_sixty_cases(tmp_path):
    from quantkit.estimate import compare_impl
    code, lines = compare_impl(LABS / "m11" / "solution" / "estimate.py")
    assert code == 0 and lines == ["your estimator agrees on 60 of 60 cases"]


def test_an_estimator_without_the_rounding_is_named_at_its_first_difference():
    from quantkit.estimate import compare_impl
    code, lines = compare_impl(LABS / "m11" / "fixtures" / "estimate-no-rounding.py")
    assert code == 1
    assert "context 100" in lines[0] and "cells" in lines[0]


def test_an_estimator_that_still_raises_not_implemented_is_reported_by_function():
    from quantkit.estimate import compare_impl
    code, lines = compare_impl(LABS / "m11" / "starter" / "estimate.py")
    assert code == 1 and "cells" in lines[0] and "not written yet" in lines[0]


def test_estimate_memory_writes_estimated_records_with_the_cache_pair_in_the_slice(tmp_path, labs_root, monkeypatch, course_gguf, capsys):
    monkeypatch.chdir(labs_root)
    init_manifest(labs_root)
    code = main(["estimate", "memory", str(course_gguf), "--context", "512", "32768", "--cache", "f16", "q8_0",
                 "--module", "m11"])
    assert code == 0
    got = {(r["metric"], r["slice"]): r for r in records_of(labs_root)}
    r = got[("kv_cache_bytes", "ctx:512/k:f16/v:f16")]
    assert r["value"] == 6 * MIB and r["unit"] == "bytes" and r["evidence"] == "estimated" and r["stats"] is None
    assert got[("kv_cache_bytes", "ctx:32768/k:q8_0/v:q8_0")]["value"] == 204 * MIB
    assert len(got) == 4
    out = capsys.readouterr().out
    assert "12,288" in out and "6,528" in out and "layers 24" in out and "head dimension 64" in out


def test_estimate_memory_accepts_a_cache_pair_and_sums_k_and_v_apart(tmp_path, labs_root, monkeypatch, course_gguf):
    monkeypatch.chdir(labs_root)
    init_manifest(labs_root)
    assert main(["estimate", "memory", str(course_gguf), "--context", "4096", "--cache", "q4_0/f16", "--module", "m11"]) == 0
    r = {x["slice"]: x for x in records_of(labs_root)}["ctx:4096/k:q4_0/v:f16"]
    assert r["value"] == 4096 * 24 * 2 * 64 * (0.5625 + 2)


def test_estimate_memory_with_sequences_adds_the_total_for_n_sequences(tmp_path, labs_root, monkeypatch, course_gguf):
    monkeypatch.chdir(labs_root)
    init_manifest(labs_root)
    assert main(["estimate", "memory", str(course_gguf), "--context", "1000", "--cache", "f16", "--sequences", "8",
                 "--module", "m11"]) == 0
    r = {x["slice"]: x for x in records_of(labs_root)}["ctx:1000/k:f16/v:f16/seqs:8"]
    assert r["value"] == 8 * 1024 * 12288


def test_estimate_memory_from_a_config_uses_the_config_name_as_the_artifact(tmp_path, labs_root, monkeypatch, capsys):
    monkeypatch.chdir(labs_root)
    init_manifest(labs_root)
    path = tmp_path / "qwen2.5-7b-instruct.config.json"
    path.write_text(json.dumps(QWEN_7B_CONFIG))
    assert main(["estimate", "memory", "--config", str(path), "--context", "32768", "--cache", "bf16", "--module", "m11"]) == 0
    r = records_of(labs_root)[0]
    assert r["artifact"]["name"] == "qwen2.5-7b-instruct.config.json" and r["artifact"]["precision"] == "bf16"
    assert r["value"] == 32768 * 57344 and r["evidence"] == "estimated"
    assert "1.75 GiB" in capsys.readouterr().out


def test_estimate_memory_with_a_sliding_window_exits_2(tmp_path, labs_root, monkeypatch, capsys):
    monkeypatch.chdir(labs_root)
    init_manifest(labs_root)
    path = make_course_gguf(tmp_path / "swa.gguf", sliding_window=4096)
    assert main(["estimate", "memory", str(path), "--context", "512", "--cache", "f16", "--module", "m11"]) == 2
    assert "every layer is full attention" in capsys.readouterr().err


def test_estimate_memory_with_impl_exits_1_when_the_learner_file_disagrees(tmp_path, labs_root, monkeypatch, course_gguf, capsys):
    monkeypatch.chdir(labs_root)
    init_manifest(labs_root)
    code = main(["estimate", "memory", str(course_gguf), "--context", "512", "--cache", "f16", "--impl",
                 str(LABS / "m11" / "fixtures" / "estimate-no-rounding.py"), "--module", "m11"])
    assert code == 1
    assert "context 100" in capsys.readouterr().out


def test_cache_budget_prints_how_many_tokens_and_requests_fit_per_cache_type(tmp_path, labs_root, monkeypatch, capsys):
    monkeypatch.chdir(labs_root)
    init_manifest(labs_root)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(QWEN_7B_CONFIG))
    assert main(["estimate", "memory", "--config", str(path), "--cache-budget", "4GiB", "--request-tokens", "4224",
                 "--cache", "bf16", "fp8", "--module", "m11"]) == 0
    out = capsys.readouterr().out
    assert "74,898" in out and "149,796" in out and "17 requests" in out and "35 requests" in out
    records = {r["slice"]: r for r in records_of(labs_root)}
    assert set(records) == {"budget:4GiB/k:bf16/v:bf16", "budget:4GiB/k:f8_e4m3/v:f8_e4m3"}
    assert records["budget:4GiB/k:bf16/v:bf16"]["value"] == 74898 * 57344
    assert "74898 tokens" in records["budget:4GiB/k:bf16/v:bf16"]["note"]
    assert records["budget:4GiB/k:f8_e4m3/v:f8_e4m3"]["value"] == 149796 * 28672
    assert {r["evidence"] for r in records.values()} == {"estimated"}


# ---- helpers shared by the tasks below -------------------------------------------------------------------

LLAMA_VERSION_TEXT = "version: 1.2.0 (build 13368, commit 7b923e60a)\nbuilt with AppleClang 21 for Darwin arm64\n"


def fake_program(folder, name, body):
    path = Path(folder) / name
    path.write_text(f"#!{sys.executable}\n{body}")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


@pytest.fixture
def llama_bin(tmp_path, monkeypatch):
    folder = tmp_path / "bin"
    folder.mkdir()
    fake_program(folder, "llama-cli", f"import sys\nsys.stderr.write({LLAMA_VERSION_TEXT!r})\n")
    monkeypatch.setenv("PATH", f"{folder}{os.pathsep}{os.environ['PATH']}")
    return folder


@pytest.fixture
def labs_root(tmp_path_factory, monkeypatch):
    root = tmp_path_factory.mktemp("labs")
    pins = {"python": "3.12", "packages": "see uv.lock",
            "tools": {"llama.cpp": {"version": "1.2.0", "probe": "llama-cli --version", "from": "m8"}},
            "models": {"qwen2.5-0.5b-instruct": {"repo": "Qwen/Qwen2.5-0.5B-Instruct", "revision": "7" * 40,
                                                  "licence": "apache-2.0"}},
            "datasets": {"invoices": {"source": "test", "revision": "1" * 64}}}
    (root / "pins.json").write_text(json.dumps(pins))
    (root / "m11").mkdir()
    (root / "m8").mkdir()
    return root


@pytest.fixture(autouse=True)
def _llama_on_path(llama_bin):
    return llama_bin


def init_manifest(root, module="m11"):
    code = main(["manifest", "init", "--module", module, "--model", "qwen2.5-0.5b-instruct", "--data", "invoices",
                 "--runtime", "llama.cpp", "--device-id", "test-machine", "--threads", "4", "--context", "2048"])
    assert code == 0
    return root


def records_of(root, module="m11"):
    path = root / module / "work" / "results.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []


# ---- task 2: command builders and log parsers -------------------------------------------------------------

def fixture(name):
    return (FIXTURES / name).read_text()


def test_completion_command_is_the_cpu_one_shot_with_cache_flags_and_verbose_logs():
    from quantkit.measure.llama import completion_command
    assert completion_command("llama-completion", "m.gguf", 512, 4, "q8_0", "f16", "auto", 451) == [
        "llama-completion", "-m", "m.gguf", "-p", "Hi", "-n", "1", "-c", "512", "-t", "4", "-dev", "none",
        "-lm", "none", "-ctk", "q8_0", "-ctv", "f16", "-fa", "auto", "-lv", "4", "-no-cnv", "--temp", "0",
        "--seed", "451"]


def test_the_default_server_command_is_the_module_8_command_byte_for_byte():
    from quantkit.measure.llama import server_command
    assert server_command("llama-server", "m.gguf", 2048, 4, 0.0, 451, 8080) == [
        "llama-server", "-m", "m.gguf", "-c", "2048", "-t", "4", "-dev", "none", "--temp", "0.0", "--seed", "451",
        "-np", "1", "--port", "8080"]


def test_server_keywords_add_their_flags_in_a_fixed_order():
    from quantkit.measure.llama import server_command
    command = server_command("llama-server", "m.gguf", 8192, 4, 0.0, 451, 8080, slots=4, k_type="q8_0",
                             v_type="f16", flash_attn="auto", unified=True, metrics=True, log_verbosity=4,
                             host="127.0.0.1")
    assert command[command.index("-np"):] == ["-np", "4", "-ctk", "q8_0", "-ctv", "f16", "-fa", "auto", "-kvu",
                                             "--metrics", "-lv", "4", "--port", "8080", "--host", "127.0.0.1"]


def test_a_cache_type_given_for_k_only_leaves_v_to_the_runtime_default():
    from quantkit.measure.llama import server_command
    command = server_command("llama-server", "m.gguf", 2048, 4, 0.0, 451, 1, k_type="q8_0")
    assert "-ctk" in command and "-ctv" not in command


def test_parse_kv_line_reads_bytes_cells_layers_and_the_two_types():
    from quantkit.measure.llama import parse_kv_line
    got = parse_kv_line(fixture("completion-log-k-q8_0-v-f16-4096.txt"))
    assert got == {"bytes": 36.75 * MIB, "cells": 4096, "layers": 24, "seqs": 1, "k_type": "q8_0", "v_type": "f16",
                   "k_bytes": 12.75 * MIB, "v_bytes": 24.00 * MIB}


def test_parse_kv_line_is_none_when_the_log_has_no_such_line():
    from quantkit.measure.llama import parse_kv_line
    assert parse_kv_line("nothing here\n") is None


def test_parse_compute_buffer_reads_the_last_one_in_bytes():
    from quantkit.measure.llama import parse_compute_buffer
    assert parse_compute_buffer(fixture("completion-log-k-q8_0-v-f16-4096.txt")) == round(309.52 * MIB)
    assert parse_compute_buffer("nothing\n") is None


def test_parse_breakdown_reads_the_last_host_row_and_the_repacked_weights():
    from quantkit.measure.llama import parse_breakdown
    got = parse_breakdown(fixture("completion-log-k-q8_0-v-f16-4096.txt"))
    assert got == {"model_mib": 303, "context_mib": 37, "compute_mib": 309, "repack_mib": 208, "total_mib": 649}


def test_parse_breakdown_without_repacked_weights_has_zero_for_them():
    from quantkit.measure.llama import parse_breakdown
    text = "0.00.1 I common_memory_breakdown_print: |   - Host               |                  615 =   303 +       6 +     306                |\n"
    assert parse_breakdown(text)["repack_mib"] == 0


def test_parse_refusal_gives_the_first_error_not_the_generic_last_one():
    from quantkit.measure.llama import parse_refusal
    assert parse_refusal(fixture("completion-refusal-fa-off.txt")) == "quantized V cache requires flash_attn to be enabled"
    assert parse_refusal("0.00.1 I all fine\n") is None


# ---- task 3: `qk measure cache` ---------------------------------------------------------------------------

FAKE_COMPLETION = r'''
import json, os, re, sys
args = sys.argv[1:]
def opt(name, default=None):
    return args[args.index(name) + 1] if name in args else default
log = {folder!r} + "/completion-calls.jsonl"
open(log, "a").write(json.dumps({{"args": args, "env": sorted(os.environ)}}) + "\n")
# values per block, bytes per block (planted here, not imported from the kit)
size = {{"f16": (1, 2), "q8_0": (32, 34), "q4_0": (32, 18)}}
def row(kind, n=128):
    v, b = size[kind]
    return (n // v) * b
mib = 1024 * 1024
ctx = int(opt("-c")); k, v, fa = opt("-ctk", "f16"), opt("-ctv", "f16"), opt("-fa", "auto")
model = os.path.basename(opt("-m"))
if fa == "off" and v != "f16":
    sys.stderr.write(open({fixtures!r} + "/completion-refusal-fa-off.txt").read())
    sys.exit(1)
cells = -(-ctx // 256) * 256
kb, vb = 24 * row(k) * cells, 24 * row(v) * cells
extra = int(open({folder!r} + "/kv-extra.txt").read()) if os.path.exists({folder!r} + "/kv-extra.txt") else 0
weights = {{"llm-q4_k_m.gguf": (303, 208), "llm-q8_0.gguf": (638, 0)}}[model]
compute = 306 if ctx < 4096 else 337
kv_mib = (kb + vb + extra) / mib
ctx_mib = round(kv_mib)
sys.stderr.write(f"0.00.190.050 I common_memory_breakdown_print: |   - Host               |                  {{sum(weights) + ctx_mib + 612}} = {{weights[0]}} + {{ctx_mib:7d}} + 612                |\n")
sys.stderr.write(f"0.00.406.552 I llama_kv_cache: size = {{kv_mib:7.2f}} MiB ({{cells:5d}} cells,  24 layers,  1/1 seqs), K ({{k}}): {{kb / mib:7.2f}} MiB, V ({{v}}): {{vb / mib:7.2f}} MiB\n")
sys.stderr.write(f"0.00.410.115 I sched_reserve:        CPU compute buffer size =   {{compute}}.00 MiB\n")
sys.stderr.write(f"0.00.461.942 I common_memory_breakdown_print: |   - Host               |                  {{weights[0] + ctx_mib + compute}} = {{weights[0]}} +      {{ctx_mib}} +     {{compute}}                |\n")
if weights[1]:
    sys.stderr.write(f"0.00.461.942 I common_memory_breakdown_print: |   - CPU_REPACK         |                  {{weights[1]}} = {{weights[1]}} +       0 +       0                |\n")
'''


@pytest.fixture
def completion(tmp_path, llama_bin):
    fake_program(llama_bin, "llama-completion", FAKE_COMPLETION.format(folder=str(llama_bin), fixtures=str(FIXTURES)))
    return llama_bin


def completion_calls(folder):
    path = Path(folder) / "completion-calls.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []


def stub_gguf(root, name):
    return make_course_gguf(root / "m11" / "work" / name)


def write_runs(root, weights=("llm-q4_k_m.gguf",), cache=("f16", "q8_0"), context=(512,), flash="auto", extra=""):
    for name in weights:
        if not (root / "m11" / "work" / name).exists():
            stub_gguf(root, name)
    path = root / "m11" / "runs.toml"
    names = ", ".join(f'"m11/work/{w}"' for w in weights)
    path.write_text(f'weights = [{names}]\ncache = [{", ".join(chr(34) + c + chr(34) for c in cache)}]\n'
                    f'context = [{", ".join(str(c) for c in context)}]\nflash_attn = "{flash}"\nthreads = 4\n'
                    f'repetitions = 3\n{extra}')
    return path


@pytest.fixture
def cache_ready(labs_root, monkeypatch, completion):
    monkeypatch.chdir(labs_root)
    init_manifest(labs_root)
    return labs_root


def test_two_rows_give_eight_records_and_the_peak_has_a_count_of_three(cache_ready, capsys):
    runs = write_runs(cache_ready)
    assert main(["measure", "cache", "--runs", str(runs), "--module", "m11"]) == 0
    records = records_of(cache_ready)
    assert len(records) == 8
    by = {(r["metric"], r["slice"]): r for r in records}
    kv = by[("kv_cache_bytes", "ctx:512/k:f16/v:f16")]
    assert kv["value"] == 6 * MIB and kv["evidence"] == "measured" and kv["unit"] == "bytes"
    assert kv["artifact"] == {"name": "llm-q4_k_m.gguf", "precision": "q4_k_m", "sha256": kv["artifact"]["sha256"]}
    assert by[("kv_cache_bytes", "ctx:512/k:q8_0/v:q8_0")]["value"] == round(3.19 * MIB)      # the runtime prints two decimals
    assert by[("runtime_weights_bytes", "ctx:512/k:f16/v:f16")]["value"] == 511 * MIB
    assert by[("compute_buffer_bytes", "ctx:512/k:f16/v:f16")]["value"] == 306 * MIB
    rss = by[("peak_rss_bytes", "ctx:512/k:f16/v:f16")]
    assert rss["stats"]["n"] == 3 and rss["value"] == rss["stats"]["median"] and rss["stats"]["p95"] is None
    assert rss["evidence"] == "measured" and rss["value"] > 0


def test_the_run_prints_estimate_and_report_side_by_side_with_the_gap_to_peak_memory(cache_ready, capsys):
    runs = write_runs(cache_ready)
    assert main(["measure", "cache", "--runs", str(runs), "--module", "m11"]) == 0
    out = capsys.readouterr().out
    assert "KV estimate" in out and "KV reported" in out and "peak RSS" in out and "RSS minus parts" in out
    assert "llm-q4_k_m.gguf" in out and "f16" in out and "q8_0" in out and "n 3" in out


def test_every_run_starts_the_program_in_a_scrubbed_environment_with_the_cache_flags(cache_ready, completion, monkeypatch):
    monkeypatch.setenv("SOME_UNRELATED_TOKEN", "x")
    runs = write_runs(cache_ready, cache=("q8_0/f16",))
    assert main(["measure", "cache", "--runs", str(runs), "--module", "m11"]) == 0
    calls = completion_calls(completion)
    assert len(calls) == 3
    args = calls[0]["args"]
    assert args[args.index("-ctk") + 1] == "q8_0" and args[args.index("-ctv") + 1] == "f16"
    assert "-lm" in args and args[args.index("-lm") + 1] == "none"
    assert "SOME_UNRELATED_TOKEN" not in calls[0]["env"]


def test_a_refusal_exits_2_names_the_row_and_leaves_results_untouched(cache_ready, capsys):
    ok = write_runs(cache_ready, cache=("f16",))
    assert main(["measure", "cache", "--runs", str(ok), "--module", "m11"]) == 0
    path = cache_ready / "m11" / "work" / "results.jsonl"
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    capsys.readouterr()
    runs = write_runs(cache_ready, cache=("f16", "q8_0"), flash="off")
    assert main(["measure", "cache", "--runs", str(runs), "--module", "m11"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("qk: llama.cpp refused: quantized V cache requires flash_attn to be enabled")
    assert "weights q4_k_m" in err and "cache q8_0/q8_0" in err and "context 512" in err
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before


def test_an_unknown_cache_type_exits_2_before_anything_runs(cache_ready, completion, capsys):
    runs = write_runs(cache_ready, cache=("f16", "q3_k"))
    assert main(["measure", "cache", "--runs", str(runs), "--module", "m11"]) == 2
    assert "q3_k" in capsys.readouterr().err
    assert completion_calls(completion) == []


def test_a_missing_weights_file_exits_2_before_anything_runs(cache_ready, completion, capsys):
    runs = cache_ready / "m11" / "runs.toml"
    runs.write_text('weights = ["m11/work/nope.gguf"]\ncache = ["f16"]\ncontext = [512]\n')
    assert main(["measure", "cache", "--runs", str(runs), "--module", "m11"]) == 2
    assert "nope.gguf" in capsys.readouterr().err and completion_calls(completion) == []


def test_flash_attention_must_be_on_off_or_auto(cache_ready, capsys):
    runs = write_runs(cache_ready, flash="maybe")
    assert main(["measure", "cache", "--runs", str(runs), "--module", "m11"]) == 2
    assert "flash_attn" in capsys.readouterr().err


def test_a_report_that_disagrees_with_the_estimate_exits_1_and_writes_nothing(cache_ready, completion, capsys):
    (completion / "kv-extra.txt").write_text(str(2 * MIB))
    runs = write_runs(cache_ready, cache=("f16",))
    assert main(["measure", "cache", "--runs", str(runs), "--module", "m11"]) == 1
    assert "estimate and report differ" in capsys.readouterr().out
    assert records_of(cache_ready) == []


def test_the_runs_file_defaults_are_auto_flash_attention_three_repetitions_and_the_manifest_threads(cache_ready, completion):
    runs = cache_ready / "m11" / "runs.toml"
    stub_gguf(cache_ready, "llm-q4_k_m.gguf")
    runs.write_text('weights = ["m11/work/llm-q4_k_m.gguf"]\ncache = ["f16"]\ncontext = [512]\n')
    assert main(["measure", "cache", "--runs", str(runs), "--module", "m11"]) == 0
    calls = completion_calls(completion)
    assert len(calls) == 3
    args = calls[0]["args"]
    assert args[args.index("-fa") + 1] == "auto" and args[args.index("-t") + 1] == "4"


# ---- task 4: `qk compare --memory` ------------------------------------------------------------------------

def plant(root, file, k, v, context, *, kv, weights, compute, rss, evidence="measured", module="m11"):
    """Planted measured records for one run (test data, not a measurement). Sizes in MiB."""
    from quantkit.manifest import manifest_sha256
    from quantkit.results import append_record, make_record
    digest = manifest_sha256(root / module / "work" / "manifest.json")
    precision = file[4:-5]
    slice_ = f"ctx:{context}/k:{k}/v:{v}"
    for metric, value in (("kv_cache_bytes", kv), ("runtime_weights_bytes", weights), ("compute_buffer_bytes", compute),
                          ("peak_rss_bytes", rss)):
        number = round(value * MIB)
        stats = {"n": 3, "median": float(number), "p95": None, "min": float(number), "max": float(number),
                 "stdev": 0.0} if metric == "peak_rss_bytes" else None
        append_record(root / module / "work" / "results.jsonl",
                      make_record(digest, file, precision, metric, number, "bytes", slice=slice_, evidence=evidence,
                                  stats=stats))


def plant_grid(root, contexts=(512, 32768)):
    """Q8_0 and Q4_K_M weights, f16 and q8_0 caches; the cache grows with the context as the formula says."""
    kv = {("f16", 512): 6.0, ("q8_0", 512): 3.19, ("f16", 32768): 384.0, ("q8_0", 32768): 204.0}
    rss_base = {"llm-q8_0.gguf": 800.0, "llm-q4_k_m.gguf": 670.0}
    weights = {"llm-q8_0.gguf": 638, "llm-q4_k_m.gguf": 511}
    for file in ("llm-q8_0.gguf", "llm-q4_k_m.gguf"):
        for cache in ("f16", "q8_0"):
            for context in contexts:
                size = kv[(cache, context)]
                plant(root, file, cache, cache, context, kv=size, weights=weights[file], compute=306 if context < 4096 else 337,
                      rss=rss_base[file] + size - (0.0 if context == 512 else 0.0))


def test_the_memory_comparison_gives_the_weights_and_cache_savings_at_each_context(cache_ready, capsys):
    plant_grid(cache_ready)
    assert main(["compare", "--memory", "--module", "m11"]) == 0
    report = json.loads((cache_ready / "m11" / "work" / "report" / "memory.json").read_text())
    rows = {r["context"]: r for r in report["contexts"]}
    # weights step: 800 + 6 against 670 + 6 at 512; cache step: 676 against 670 + 3.19
    assert rows[512]["weights_change"]["peak_rss_saving_bytes"] == round(130.0 * MIB)
    assert rows[512]["cache_change"]["peak_rss_saving_bytes"] == pytest.approx(2.81 * MIB, abs=2)
    assert rows[512]["cache_change"]["reported_kv_saving_bytes"] == round(6.0 * MIB) - round(3.19 * MIB)
    assert rows[512]["weights_change"]["reported_weights_saving_bytes"] == (638 - 511) * MIB
    assert rows[512]["larger_by_reported_parts"] == "weights" and rows[32768]["larger_by_reported_parts"] == "cache"
    assert rows[512]["larger_by_peak_rss"] == "weights" and rows[32768]["larger_by_peak_rss"] == "cache"
    out = capsys.readouterr().out
    assert "512" in out and "32768" in out and "calculation" in out


def test_the_crossover_is_the_weights_saving_over_the_cache_bytes_saved_per_token(cache_ready):
    plant_grid(cache_ready)
    assert main(["compare", "--memory", "--module", "m11"]) == 0
    report = json.loads((cache_ready / "m11" / "work" / "report" / "memory.json").read_text())
    per_token = (204.0 - 384.0) / 32768 * MIB               # reported bytes per cached token, f16 against q8_0
    assert report["crossover"]["evidence"] == "calculation"
    assert report["crossover"]["bytes_saved_per_token"] == pytest.approx(-per_token, rel=1e-3)
    assert report["crossover"]["tokens"] == pytest.approx(130.0 * MIB / -per_token, rel=2e-3)


def test_a_context_with_a_missing_run_exits_1_and_names_the_context(cache_ready, capsys):
    plant_grid(cache_ready)
    plant(cache_ready, "llm-q4_k_m.gguf", "f16", "f16", 4096, kv=48.0, weights=511, compute=309, rss=720.0)
    assert main(["compare", "--memory", "--module", "m11"]) == 1
    assert "context 4096" in capsys.readouterr().out


def test_without_records_the_memory_comparison_tells_the_learner_what_to_run_first(cache_ready, capsys):
    assert main(["compare", "--memory", "--module", "m11"]) == 1
    assert "qk measure cache" in capsys.readouterr().out


def test_estimated_rows_are_listed_apart_and_marked_and_never_enter_the_savings(cache_ready, tmp_path, capsys):
    plant_grid(cache_ready)
    config = tmp_path / "qwen2.5-7b-instruct.config.json"
    config.write_text(json.dumps(QWEN_7B_CONFIG))
    assert main(["estimate", "memory", "--config", str(config), "--context", "32768", "--cache", "bf16", "--module", "m11"]) == 0
    capsys.readouterr()
    assert main(["compare", "--memory", "--module", "m11"]) == 0
    out = capsys.readouterr().out
    assert "estimated" in out and "1.75 GiB" in out
    report = json.loads((cache_ready / "m11" / "work" / "report" / "memory.json").read_text())
    assert [r["artifact"] for r in report["estimated"]] == ["qwen2.5-7b-instruct.config.json"]
    assert all(r["evidence"] == "estimated" for r in report["estimated"])
    assert {r["context"] for r in report["contexts"]} == {512, 32768}


# ---- task 5: `qk measure extraction --cache` --------------------------------------------------------------

@pytest.fixture
def extraction_ready(labs_root, monkeypatch, llama_bin, tmp_path):
    from test_m8_kit import fake_server, messages_file, replies_for
    monkeypatch.chdir(labs_root)
    init_manifest(labs_root)
    path, rows = messages_file(tmp_path)
    fake_server(llama_bin, replies_for(rows, "q5_k_m"))
    gguf_path = make_course_gguf(tmp_path / "llm-q4_k_m.gguf")
    return {"root": labs_root, "messages": path, "gguf": gguf_path, "bin": llama_bin}


def run_cache_extraction(ready, cache):
    args = ["measure", "extraction", str(ready["gguf"]), "--module", "m11", "--precision", "q4_k_m",
            "--messages", str(ready["messages"])]
    return main(args + (["--cache", cache] if cache else []))


def test_extraction_with_a_cache_pair_starts_the_server_with_those_cache_types(extraction_ready):
    assert run_cache_extraction(extraction_ready, "q4_0/f16") == 0
    args = json.loads((extraction_ready["bin"] / "server-args.json").read_text())
    assert args[args.index("-ctk") + 1] == "q4_0" and args[args.index("-ctv") + 1] == "f16"
    assert args[args.index("-np") + 1] == "1" and args[args.index("--host") + 1] == "127.0.0.1"
    assert "-fa" not in args                                  # flash attention stays at the runtime default


def test_a_bare_cache_type_sets_k_and_v(extraction_ready):
    assert run_cache_extraction(extraction_ready, "q8_0") == 0
    args = json.loads((extraction_ready["bin"] / "server-args.json").read_text())
    assert args[args.index("-ctk") + 1] == "q8_0" and args[args.index("-ctv") + 1] == "q8_0"


def test_the_replies_and_the_slices_carry_the_cache_pair(extraction_ready, capsys):
    assert run_cache_extraction(extraction_ready, "q4_0/f16") == 0
    root = extraction_ready["root"]
    assert (root / "m11" / "work" / "replies" / "llm-q4_k_m-kq4_0-vf16.jsonl").is_file()
    assert not (root / "m11" / "work" / "replies" / "llm-q4_k_m.jsonl").exists()
    got = {(r["metric"], r["slice"]) for r in records_of(root)}
    assert ("exact_field", "k:q4_0/v:f16") in got and ("exact_field", "field:amount/k:q4_0/v:f16") in got
    assert ("exact_field", "unwrapped/k:q4_0/v:f16") in got and ("exact_field", None) not in got
    assert "cache K q4_0, V f16" in capsys.readouterr().out


def test_without_a_cache_option_the_extraction_is_the_module_8_one(extraction_ready):
    assert run_cache_extraction(extraction_ready, None) == 0
    root = extraction_ready["root"]
    assert (root / "m11" / "work" / "replies" / "llm-q4_k_m.jsonl").is_file()
    assert ("exact_field", None) in {(r["metric"], r["slice"]) for r in records_of(root)}
    args = json.loads((extraction_ready["bin"] / "server-args.json").read_text())
    assert "-ctk" not in args and "--host" not in args


def test_new_failures_are_listed_against_the_f16_cache_replies_of_the_same_file(extraction_ready, capsys):
    assert run_cache_extraction(extraction_ready, "f16") == 0
    capsys.readouterr()
    from test_m8_kit import fake_server, replies_for
    messages = [json.loads(l) for l in extraction_ready["messages"].read_text().splitlines()]
    fake_server(extraction_ready["bin"], {m["text"]: "not json at all" for m in messages})
    assert run_cache_extraction(extraction_ready, "q4_0") == 0
    out = capsys.readouterr().out
    assert "new failures against the f16 cache:" in out and "none" not in out.split("new failures against the f16 cache:")[1].splitlines()[0]


# ---- task 6: `qk compare --cache-quality` -----------------------------------------------------------------

M8_FIXTURES = Path(__file__).parent / "fixtures" / "m8"


def plant_replies(root, pairs, stem="llm-q4_k_m"):
    """Copy captured module 8 replies in as the replies of each cache pair: {pair: fixture name}."""
    folder = root / "m11" / "work" / "replies"
    folder.mkdir(parents=True, exist_ok=True)
    for pair, source in pairs.items():
        k, _, v = pair.partition("/")
        v = v or k
        (folder / f"{stem}-k{k}-v{v}.jsonl").write_text((M8_FIXTURES / f"replies-{source}.jsonl").read_text())


def counts(name):
    rows = [json.loads(l) for l in (M8_FIXTURES / f"replies-{name}.jsonl").read_text().splitlines()]
    return (sum(sum(r["flags"].values()) for r in rows), sum(all(r["flags"].values()) for r in rows), len(rows))


def test_cache_quality_counts_fields_records_identical_replies_and_new_failures(cache_ready, capsys):
    plant_replies(cache_ready, {"f16": "q4_k_m", "q4_0": "q2_k"})
    stem_file = cache_ready / "m11" / "work" / "llm-q4_k_m.gguf"
    make_course_gguf(stem_file)
    assert main(["compare", "--cache-quality", str(stem_file), "--module", "m11"]) == 0
    report = json.loads((cache_ready / "m11" / "work" / "report" / "memory.json").read_text())
    rows = {r["cache"]: r for r in report["cache_quality"]}
    fields, records, total = counts("q4_k_m")
    assert rows["f16"]["fields_correct"] == fields and rows["f16"]["fields_total"] == total * 4
    assert rows["f16"]["records_correct"] == records and rows["f16"]["same_reply_as_f16"] == total
    assert rows["f16"]["new_failures"] == []
    f2, r2, _ = counts("q2_k")
    assert rows["q4_0"]["fields_correct"] == f2 and rows["q4_0"]["records_correct"] == r2
    a = [json.loads(l)["reply"] for l in (M8_FIXTURES / "replies-q4_k_m.jsonl").read_text().splitlines()]
    b = [json.loads(l)["reply"] for l in (M8_FIXTURES / "replies-q2_k.jsonl").read_text().splitlines()]
    assert rows["q4_0"]["same_reply_as_f16"] == sum(x == y for x, y in zip(a, b))
    out = capsys.readouterr().out
    assert "f16" in out and "q4_0" in out and f"of {total * 4}" in out.replace("fields correct", "")


def test_cache_quality_without_the_f16_replies_exits_1_and_says_to_run_it_first(cache_ready, capsys):
    plant_replies(cache_ready, {"q4_0": "q2_k"})
    stem_file = cache_ready / "m11" / "work" / "llm-q4_k_m.gguf"
    make_course_gguf(stem_file)
    assert main(["compare", "--cache-quality", str(stem_file), "--module", "m11"]) == 1
    assert "--cache f16" in capsys.readouterr().out


def test_cache_quality_keeps_the_memory_table_and_the_memory_table_keeps_the_quality_rows(cache_ready):
    plant_grid(cache_ready)
    plant_replies(cache_ready, {"f16": "q4_k_m", "q8_0": "q5_k_m"})
    stem_file = cache_ready / "m11" / "work" / "llm-q4_k_m.gguf"
    make_course_gguf(stem_file)
    assert main(["compare", "--memory", "--module", "m11"]) == 0
    assert main(["compare", "--cache-quality", str(stem_file), "--module", "m11"]) == 0
    report = json.loads((cache_ready / "m11" / "work" / "report" / "memory.json").read_text())
    assert report["contexts"] and len(report["cache_quality"]) == 2
    assert main(["compare", "--memory", "--module", "m11"]) == 0
    assert len(json.loads((cache_ready / "m11" / "work" / "report" / "memory.json").read_text())["cache_quality"]) == 2


# ---- task 7: the trace/1 schema, the request files, `qk trace run` and `qk trace read` -------------------------

FAKE_TRACE_SERVER = r'''
import json, os, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
args = sys.argv[1:]
folder = {folder!r}
port = int(args[args.index("--port") + 1])
slots = int(args[args.index("-np") + 1]); total = int(args[args.index("-c") + 1])
per_slot = total if "-kvu" in args else total // slots
open(folder + "/server.pid", "w").write(str(os.getpid()))
json.dump(args, open(folder + "/server-args.json", "w"))
active = [0]; lock = threading.Lock()

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def _send(self, code, body, kind="application/json"):
        data = body.encode()
        self.send_response(code); self.send_header("Content-Type", kind); self.send_header("Content-Length", str(len(data)))
        self.end_headers(); self.wfile.write(data)
    def do_GET(self):
        if self.path == "/health": return self._send(200, '{{"status": "ok"}}')
        if self.path == "/slots":
            with lock: busy = active[0]
            return self._send(200, json.dumps([{{"id": i, "n_ctx": per_slot, "is_processing": i < busy}} for i in range(slots)]))
        if self.path == "/metrics": return self._send(200, open({fixtures!r} + "/metrics-after.txt").read(), "text/plain")
        self._send(404, "{{}}")
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        text = body["messages"][-1]["content"]
        words = len(text.split())
        if words > per_slot:
            return self._send(400, open({fixtures!r} + "/slots-400-body.json").read())
        with lock: active[0] += 1
        try:
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.send_header("Transfer-Encoding", "chunked"); self.end_headers()
            def chunk(obj):
                data = ("data: " + json.dumps(obj) + "\n\n").encode()
                self.wfile.write(("%x\r\n" % len(data)).encode() + data + b"\r\n"); self.wfile.flush()
            time.sleep(0.05)
            for i in range(5):
                chunk({{"choices": [{{"delta": {{"content": "tok%d " % i}}}}]}})
                time.sleep(0.02)
            chunk({{"choices": [], "usage": {{"prompt_tokens": words, "completion_tokens": 5}}}})
            data = b"data: [DONE]\n\n"
            self.wfile.write(("%x\r\n" % len(data)).encode() + data + b"\r\n0\r\n\r\n"); self.wfile.flush()
        finally:
            with lock: active[0] -= 1

ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
'''


@pytest.fixture
def trace_ready(labs_root, monkeypatch, llama_bin, tmp_path):
    monkeypatch.chdir(labs_root)
    init_manifest(labs_root)
    fake_program(llama_bin, "llama-server", FAKE_TRACE_SERVER.format(folder=str(llama_bin), fixtures=str(FIXTURES)))
    make_course_gguf(labs_root / "m11" / "work" / "llm-q4_k_m.gguf")
    return {"root": labs_root, "bin": llama_bin}


def words(text):
    return len(text.split())


def write_requests(path, kinds, size=None):
    """A request file for the fake server: one line per kind, prompt = that many words."""
    sizes = size or {"short": 10, "long": 40}
    lines = [{"id": i, "kind": kind, "prompt": " ".join(["w"] * sizes[kind]), "max_tokens": 5}
             for i, kind in enumerate(kinds)]
    Path(path).write_text("".join(json.dumps(l) + "\n" for l in lines))
    return Path(path)


def make_trace(n, *, rejected=0, concurrency=4, kind_of=lambda i: "short", ttft=lambda i: 100.0 + i, wall=10.0,
               busy=4, source="llama.cpp"):
    requests = []
    for i in range(n):
        bad = i < rejected
        requests.append({"id": i, "kind": kind_of(i), "prompt_tokens": 100, "output_tokens": 0 if bad else 20,
                         "start_s": float(i) * 0.1, "first_token_s": None if bad else i * 0.1 + ttft(i) / 1000,
                         "end_s": i * 0.1 + 1.0, "ttft_ms": None if bad else ttft(i),
                         "itl_ms": None if bad else 10.0 + i, "token_gaps_ms": None,
                         "status": "rejected" if bad else "ok",
                         "error": "request exceeds the available context size" if bad else None})
    return {"schema": "trace/1", "source": source,
            "runtime": {"name": "llama.cpp", "version": "1.2.0", "build": "build 13368, commit 7b923e60a"},
            "model": "llm-q4_k_m.gguf", "precision": "q4_k_m", "cache": {"k": "f16", "v": "f16"}, "slots": 4,
            "context_per_slot": 2048, "unified": False, "concurrency": concurrency, "threads": 4,
            "requests_file": "requests-16.jsonl", "requests_sha256": "0" * 64, "wall_s": wall, "requests": requests,
            "busy_slots_max": busy, "server_metrics": None}


def test_a_valid_trace_passes_the_schema_and_one_without_concurrency_does_not():
    from quantkit.schemas import validate
    trace = make_trace(16)
    assert validate("trace", trace) == []
    del trace["concurrency"]
    assert any("concurrency" in p for p in validate("trace", trace))


def test_p95_is_null_below_100_requests_and_the_nearest_rank_above():
    from quantkit.trace import P95_MIN_REQUESTS, latency_stats
    assert P95_MIN_REQUESTS == 100
    few = latency_stats([float(i) for i in range(1, 17)])
    assert few["n"] == 16 and few["p95"] is None and few["max"] == 16.0 and few["median"] == 8.5
    many = latency_stats([float(i) for i in range(1, 121)])
    assert many["n"] == 120 and many["p95"] == 114.0           # rank ceil(0.95 x 120) = 114


def test_the_request_sets_are_deterministic_and_have_the_planned_shape():
    from quantkit.trace import build_request_sets
    messages = [{"id": i, "text": f"Invoice INV-{i} for $10.00 is due on 2 June 2026."} for i in range(1, 25)]
    a = build_request_sets(messages, words)
    b = build_request_sets(messages, words)
    assert a == b and hashlib.sha256(json.dumps(a).encode()).hexdigest() == hashlib.sha256(json.dumps(b).encode()).hexdigest()
    assert [r["kind"] for r in a["requests-16"]].count("short") == 12 and [r["kind"] for r in a["requests-16"]].count("long") == 4
    assert [r["kind"] for r in a["requests-16"]][3] == "long" and [r["kind"] for r in a["requests-16"]][2] == "short"
    assert len(a["requests-short-120"]) == 120 and {r["kind"] for r in a["requests-short-120"]} == {"short"}
    assert len(a["requests-long-3k"]) == 1 and a["requests-long-3k"][0]["kind"] == "long"
    assert len({r["prompt"] for r in a["requests-16"]}) == 16               # no two requests are alike


def test_qk_trace_requests_writes_the_three_files_and_says_where(trace_ready, capsys, tmp_path, monkeypatch):
    root = trace_ready["root"]
    tok = root / ".cache" / "models" / "qwen2.5-0.5b-instruct"
    tok.mkdir(parents=True)
    from tokenizers import Tokenizer, models, pre_tokenizers
    t = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    t.pre_tokenizer = pre_tokenizers.Whitespace()
    t.save(str(tok / "tokenizer.json"))
    messages = root / "messages.jsonl"
    messages.write_text("".join(json.dumps({"id": i, "text": f"Invoice INV-{i} is due."}) + "\n" for i in range(1, 25)))
    assert main(["trace", "requests", "--out", str(root / "m11" / "work"), "--messages", str(messages)]) == 0
    for name, lines in (("requests-16.jsonl", 16), ("requests-short-120.jsonl", 120), ("requests-long-3k.jsonl", 1)):
        assert len((root / "m11" / "work" / name).read_text().splitlines()) == lines
    assert "requests-16.jsonl" in capsys.readouterr().out


def test_the_16_request_trace_prints_a_count_beside_every_statistic_and_no_p95(trace_ready, tmp_path, capsys):
    root = trace_ready["root"]
    path = tmp_path / "cpu-conc4.json"
    path.write_text(json.dumps(make_trace(16, kind_of=lambda i: "long" if i % 4 == 3 else "short")))
    assert main(["trace", "read", str(path), "--module", "m11"]) == 0
    out = capsys.readouterr().out
    assert "time to first token" in out and "(n 16)" in out and "(n 12)" in out and "(n 4)" in out
    assert "p95 not reported: 16 requests, at least 100 needed" in out
    got = {(r["metric"], r["slice"]): r for r in records_of(root)}
    ttft = got[("ttft_ms", "conc:4")]
    assert ttft["stats"]["n"] == 16 and ttft["stats"]["p95"] is None and ttft["unit"] == "ms"
    assert ttft["evidence"] == "measured" and ttft["value"] == ttft["stats"]["median"]
    assert got[("ttft_ms", "conc:4/kind:long")]["stats"]["n"] == 4
    assert got[("itl_ms", "conc:4")]["stats"]["n"] == 16
    assert got[("throughput_rps", "conc:4")]["value"] == pytest.approx(16 / 10.0)
    assert got[("throughput_tokens_per_s", "conc:4")]["value"] == pytest.approx(16 * 20 / 10.0)
    assert got[("throughput_tokens_per_s", "conc:4")]["unit"] == "tokens/s"


def test_a_120_request_trace_reports_p95_and_names_the_request_set(trace_ready, tmp_path, capsys):
    root = trace_ready["root"]
    path = tmp_path / "cpu-conc4-short-120.json"
    trace = make_trace(120, ttft=lambda i: float(i + 1))
    trace["requests_file"] = "requests-short-120.jsonl"
    path.write_text(json.dumps(trace))
    assert main(["trace", "read", str(path), "--module", "m11"]) == 0
    got = {(r["metric"], r["slice"]): r for r in records_of(root)}
    r = got[("ttft_ms", "conc:4/set:short-120")]
    assert r["stats"]["n"] == 120 and r["stats"]["p95"] == 114.0
    assert "p95 not reported" not in capsys.readouterr().out


def test_a_rejected_request_is_counted_and_left_out_of_the_time_to_first_token(trace_ready, tmp_path, capsys):
    root = trace_ready["root"]
    path = tmp_path / "t.json"
    path.write_text(json.dumps(make_trace(16, rejected=2)))
    assert main(["trace", "read", str(path), "--module", "m11"]) == 0
    out = capsys.readouterr().out
    assert "rejected 2" in out
    got = {(r["metric"], r["slice"]): r for r in records_of(root)}
    assert got[("ttft_ms", "conc:4")]["stats"]["n"] == 14


def test_a_trace_that_fails_the_schema_is_refused_with_exit_2(trace_ready, tmp_path, capsys):
    trace = make_trace(16)
    del trace["concurrency"]
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(trace))
    assert main(["trace", "read", str(path), "--module", "m11"]) == 2
    assert "concurrency" in capsys.readouterr().err


SYNTHETIC_VLLM = FIXTURES / "SYNTHETIC-TEST-FIXTURE-vllm-bench-kv-fp8_conc-32_long.json"


def test_the_vllm_bench_reader_summarises_a_synthetic_fixture_and_labels_it_supplied(trace_ready, tmp_path, capsys):
    root = trace_ready["root"]
    assert main(["trace", "read", str(SYNTHETIC_VLLM), "--format", "vllm-bench", "--module", "m11"]) == 0
    got = {(r["metric"], r["slice"]): r for r in records_of(root)}
    ttft = got[("ttft_ms", "conc:32/kind:long/kv:fp8")]
    assert ttft["evidence"] == "supplied-trace" and ttft["stats"]["n"] == 120
    assert ttft["stats"]["min"] == pytest.approx(100.0) and ttft["stats"]["p95"] == pytest.approx(100.0 + 10.0 * 113)
    assert got[("throughput_rps", "conc:32/kind:long/kv:fp8")]["value"] == pytest.approx(120 / 60.0)
    assert got[("throughput_tokens_per_s", "conc:32/kind:long/kv:fp8")]["value"] == pytest.approx(120 * 128 / 60.0)
    out = capsys.readouterr().out
    assert "(n 120)" in out and "supplied-trace" in out and "p95" in out and "not reported" not in out


def test_the_vllm_reader_names_the_key_it_cannot_find(trace_ready, tmp_path, capsys):
    doc = json.loads(SYNTHETIC_VLLM.read_text())
    del doc["ttfts"]
    path = tmp_path / "kv-fp8_conc-32_long.json"
    path.write_text(json.dumps(doc))
    assert main(["trace", "read", str(path), "--format", "vllm-bench", "--module", "m11"]) == 2
    assert "ttfts" in capsys.readouterr().err


def sums_folder(tmp_path, with_bench=True):
    folder = tmp_path / "vllm-l4"
    (folder / "bench").mkdir(parents=True)
    (folder / "bench" / SYNTHETIC_VLLM.name.replace("SYNTHETIC-TEST-FIXTURE-vllm-bench-", "")).write_text(SYNTHETIC_VLLM.read_text())
    (folder / "manifest.json").write_text(json.dumps({
        "gpu": "test GPU", "driver": "000.00", "cuda": "0.0", "vllm": "0.0.0", "torch": "0.0.0",
        "model": "test/model", "revision": "a" * 40, "kv_cache_dtypes": ["auto", "fp8"], "cache_budget": "4G",
        "cells": [{"file": "bench/kv-fp8_conc-32_long.json", "kind": "long", "concurrency": 32, "kv": "fp8", "num_prompts": 120}]}))
    (folder / "capacity-fp8-budget4g.txt").write_text("capacity line from a startup log\n")
    lines = []
    for p in sorted(folder.rglob("*")):
        if p.is_file():
            lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(folder)}")
    (folder / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    return folder


def test_a_folder_of_supplied_files_is_checked_against_its_sums_then_summarised(trace_ready, tmp_path, capsys):
    folder = sums_folder(tmp_path)
    assert main(["trace", "read", str(folder), "--module", "m11"]) == 0
    out = capsys.readouterr().out
    assert "all 3 files match SHA256SUMS" in out or "match SHA256SUMS" in out
    assert "test GPU" in out and "0.0.0" in out and "4G" in out and "capacity line from a startup log" in out
    assert "(n 120)" in out


def test_a_changed_file_in_the_folder_exits_2_and_names_it(trace_ready, tmp_path, capsys):
    folder = sums_folder(tmp_path)
    (folder / "capacity-fp8-budget4g.txt").write_text("edited\n")
    assert main(["trace", "read", str(folder), "--module", "m11"]) == 2
    assert "capacity-fp8-budget4g.txt" in capsys.readouterr().err


def test_a_folder_that_only_holds_the_not_captured_note_says_so_and_exits_0(trace_ready, tmp_path, capsys):
    folder = tmp_path / "vllm-l4"
    folder.mkdir()
    (folder / "NOT-CAPTURED.md").write_text("# Not captured\n\nThe GPU run has not been made yet.\n")
    assert main(["trace", "read", str(folder), "--module", "m11"]) == 0
    assert "not captured" in capsys.readouterr().out.lower()
    assert records_of(trace_ready["root"]) == []


def write_set(root, kinds):
    return write_requests(root / "m11" / "work" / "requests-16.jsonl", kinds)


def server_pid_gone(folder):
    import time
    pid = int((folder / "server.pid").read_text())
    for _ in range(50):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.1)
    return False


def test_trace_run_writes_one_valid_trace_per_level_and_stops_the_server(trace_ready, capsys):
    root = trace_ready["root"]
    requests = write_set(root, ["short", "short", "short", "long"] * 2)
    code = main(["trace", "run", "--requests", str(requests), "--weights", str(root / "m11" / "work" / "llm-q4_k_m.gguf"),
                 "--slots", "4", "--context", "8192", "--cache", "f16", "--concurrency", "1", "4", "--module", "m11"])
    assert code == 0
    from quantkit.schemas import validate
    for level in (1, 4):
        trace = json.loads((root / "m11" / "work" / "traces" / f"cpu-conc{level}.json").read_text())
        assert validate("trace", trace) == []
        assert trace["concurrency"] == level and trace["slots"] == 4 and trace["context_per_slot"] == 2048
        assert len(trace["requests"]) == 8 and {r["status"] for r in trace["requests"]} == {"ok"}
        assert trace["cache"] == {"k": "f16", "v": "f16"} and trace["unified"] is False
        first = trace["requests"][0]
        assert first["ttft_ms"] > 0 and first["output_tokens"] == 5 and len(first["token_gaps_ms"]) == 4
        assert trace["server_metrics"]["after"]["llamacpp:n_decode_total"] == 778.0
        assert trace["requests_sha256"] == hashlib.sha256(requests.read_bytes()).hexdigest()
    assert json.loads((root / "m11" / "work" / "traces" / "cpu-conc1.json").read_text())["busy_slots_max"] == 1
    assert json.loads((root / "m11" / "work" / "traces" / "cpu-conc4.json").read_text())["busy_slots_max"] > 1
    args = json.loads((trace_ready["bin"] / "server-args.json").read_text())
    assert args[args.index("-np") + 1] == "4" and "--metrics" in args and "-kvu" not in args
    assert args[args.index("--host") + 1] == "127.0.0.1" and args[args.index("-c") + 1] == "8192"
    assert args[args.index("-ctk") + 1] == "f16" and args[args.index("-ctv") + 1] == "f16"
    assert server_pid_gone(trace_ready["bin"])
    assert "rejected 0" in capsys.readouterr().out


def test_a_rejected_request_is_kept_and_counted_and_the_run_still_exits_0(trace_ready, capsys):
    root = trace_ready["root"]
    requests = write_requests(root / "m11" / "work" / "requests-long-3k.jsonl", ["long"], {"long": 3000})
    code = main(["trace", "run", "--requests", str(requests), "--weights", str(root / "m11" / "work" / "llm-q4_k_m.gguf"),
                 "--slots", "4", "--context", "8192", "--cache", "f16", "--concurrency", "1", "--module", "m11"])
    assert code == 0
    trace = json.loads((root / "m11" / "work" / "traces" / "cpu-conc1-long-3k.json").read_text())
    only = trace["requests"][0]
    assert only["status"] == "rejected" and "exceeds the available context size (2048 tokens)" in only["error"]
    assert "rejected 1" in capsys.readouterr().out


def test_unified_cache_accepts_the_long_request_and_adds_kvu_to_the_file_name(trace_ready, capsys):
    root = trace_ready["root"]
    requests = write_requests(root / "m11" / "work" / "requests-long-3k.jsonl", ["long"], {"long": 3000})
    code = main(["trace", "run", "--requests", str(requests), "--weights", str(root / "m11" / "work" / "llm-q4_k_m.gguf"),
                 "--slots", "4", "--context", "8192", "--cache", "f16", "--unified", "--concurrency", "1", "--module", "m11"])
    assert code == 0
    trace = json.loads((root / "m11" / "work" / "traces" / "cpu-conc1-long-3k-kvu.json").read_text())
    assert trace["unified"] is True and trace["requests"][0]["status"] == "ok"
    assert "-kvu" in json.loads((trace_ready["bin"] / "server-args.json").read_text())


# ---- task 9 (first part): the new metrics are in the result schema ----------------------------------------------

@pytest.mark.parametrize("metric,unit", [("runtime_weights_bytes", "bytes"), ("compute_buffer_bytes", "bytes"),
                                         ("throughput_tokens_per_s", "tokens/s"), ("needle_found", "fraction")])
def test_the_new_metrics_validate_and_old_records_still_do(metric, unit):
    from quantkit.results import make_record
    from quantkit.schemas import validate
    record = make_record("0" * 64, "llm-q4_k_m.gguf", "q4_k_m", metric, 1.0, unit, slice="ctx:512/k:f16/v:f16")
    assert validate("result", record) == []
    assert validate("result", make_record("0" * 64, "x", "fp32", "accuracy", 0.9, "fraction")) == []


def test_a_simulated_record_cannot_carry_the_new_speed_metric():
    from quantkit.results import make_record
    from quantkit.schemas import validate
    record = make_record("0" * 64, "x", "fp32", "throughput_tokens_per_s", 1.0, "tokens/s", evidence="simulated")
    assert validate("result", record) != []


# ---- task 8: `qk measure needle` --------------------------------------------------------------------------------

WIKI = "\n".join(" ".join(f"w{line}x{i}" for i in range(12)) for line in range(4000))


def test_the_needle_prompts_are_deterministic_for_a_seed_and_differ_between_prompts():
    from quantkit.measure.needle import build_prompts
    a = build_prompts(WIKI, 800, 4, 451, words)
    assert a == build_prompts(WIKI, 800, 4, 451, words)
    assert a != build_prompts(WIKI, 800, 4, 7, words)
    assert len({p["code"] for p in a}) == 4 and len({p["prompt"] for p in a}) == 4
    assert all(re.fullmatch(r"\d{4}-[KRTMXZ]{2}", p["code"]) for p in a)


def test_the_code_sits_after_ten_percent_of_the_passage_and_the_question_comes_last():
    from quantkit.measure.needle import build_prompts
    prompt = build_prompts(WIKI, 1000, 1, 451, words)[0]
    text = prompt["prompt"]
    at = text.index(prompt["code"])
    body_start, body_end = text.index("\n\n") + 2, text.index("\n\nQuestion:")
    assert 0.08 <= (at - body_start) / (body_end - body_start) <= 0.16
    assert text.endswith("Reply with the code only.") and prompt["tokens"] >= 1000


def test_matching_is_strict_a_truncated_code_is_not_found():
    from quantkit.measure.needle import found
    assert found("4761-KQ", "4761-KQ") and found("4761-KQ", "The code is 4761-KQ.")
    assert not found("4761-KQ", "476") and not found("4761-KQ", "4761-K") and not found("4761-KQ", "")


def test_the_context_is_the_longest_prompt_plus_twenty_percent_in_whole_256_cell_blocks():
    from quantkit.measure.needle import context_for
    assert context_for(2000) == 2560 and context_for(6000) == 7424 and context_for(213) == 256


FAKE_NEEDLE_SERVER = r'''
import json, os, re, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
args = sys.argv[1:]
folder = {folder!r}
port = int(args[args.index("--port") + 1])
cache = args[args.index("-ctk") + 1]
open(folder + "/server.pid", "w").write(str(os.getpid()))
with open(folder + "/needle-server-args.jsonl", "a") as f:
    f.write(json.dumps(args) + "\n")

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b'{{"status": "ok"}}')
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        text = body["messages"][-1]["content"]
        code = re.search(r"access code for the archive room is (\S+?)\.", text).group(1)
        reply = "47" if cache == "q4_0" else code
        data = json.dumps({{"choices": [{{"message": {{"role": "assistant", "content": reply}}}}], "usage": {{"prompt_tokens": 1}}}}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(data)

HTTPServer(("127.0.0.1", port), Handler).serve_forever()
'''


@pytest.fixture
def needle_ready(trace_ready, llama_bin):
    root = trace_ready["root"]
    fake_program(llama_bin, "llama-server", FAKE_NEEDLE_SERVER.format(folder=str(llama_bin)))
    tok = root / ".cache" / "models" / "qwen2.5-0.5b-instruct"
    tok.mkdir(parents=True)
    from tokenizers import Tokenizer, models, pre_tokenizers
    vocab = {"[UNK]": 0}
    t = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    t.pre_tokenizer = pre_tokenizers.Whitespace()
    t.save(str(tok / "tokenizer.json"))
    (root / ".cache" / "text").mkdir(parents=True)
    (root / ".cache" / "text" / "wiki.test.raw").write_text(WIKI)
    return {"root": root, "bin": llama_bin}


def test_needle_reports_found_counts_per_cache_type_and_records_them_with_a_count(needle_ready, capsys):
    root = needle_ready["root"]
    code = main(["measure", "needle", "--weights", str(root / "m11" / "work" / "llm-q4_k_m.gguf"), "--cache", "f16", "q4_0",
                 "--tokens", "800", "--count", "3", "--module", "m11"])
    assert code == 0
    out = capsys.readouterr().out
    assert "found 3 of 3" in out and "found 0 of 3" in out
    got = {(r["metric"], r["slice"]): r for r in records_of(root)}
    f16 = got[("needle_found", "k:f16/v:f16/tokens:800")]
    assert f16["value"] == 1.0 and f16["stats"]["n"] == 3 and f16["unit"] == "fraction" and f16["evidence"] == "measured"
    assert got[("needle_found", "k:q4_0/v:q4_0/tokens:800")]["value"] == 0.0
    args = [json.loads(l) for l in (needle_ready["bin"] / "needle-server-args.jsonl").read_text().splitlines()]
    assert len(args) == 2 and args[0][args[0].index("-np") + 1] == "1" and int(args[0][args[0].index("-c") + 1]) % 256 == 0
    assert args[1][args[1].index("-ctk") + 1] == "q4_0" and args[1][args[1].index("-ctv") + 1] == "q4_0"
    assert args[0][args[0].index("--host") + 1] == "127.0.0.1"
    assert server_pid_gone(needle_ready["bin"])


def test_needle_without_the_text_file_tells_the_learner_how_to_fetch_it(needle_ready, capsys):
    root = needle_ready["root"]
    (root / ".cache" / "text" / "wiki.test.raw").unlink()
    code = main(["measure", "needle", "--weights", str(root / "m11" / "work" / "llm-q4_k_m.gguf"), "--cache", "f16",
                 "--tokens", "800", "--count", "3", "--module", "m11"])
    assert code == 2 and "get_wikitext.py" in capsys.readouterr().err


# ---- task 9: predictions and `qk check m11` ---------------------------------------------------------------------

CORE_STEPS = ("m11-saves-more", "m11-cache-quality", "m11-concurrency")


def test_the_five_prediction_steps_exist_and_two_are_optional():
    from quantkit.predictions import STEPS, steps_for
    assert set(steps_for("m11")) == set(CORE_STEPS)
    for step in ("m11-gpu-capacity", "m11-needle"):
        assert STEPS[step]["module"] == "m11" and STEPS[step]["optional"] is True
    assert "saves more peak memory" in STEPS["m11-saves-more"]["question"]


def test_a_missing_observed_value_is_listed_by_the_check(cache_ready, capsys):
    assert main(["check", "m11"]) == 1
    out = capsys.readouterr().out
    for step in CORE_STEPS:
        assert f"no prediction for step {step}" in out


def plant_quality(root):
    for pair, source in {"f16": "q4_k_m", "q8_0": "q5_k_m", "q4_0": "q2_k", "q4_0/f16": "q2_k", "f16/q4_0": "q4_k_m"}.items():
        plant_replies(root, {pair: source})
    from quantkit.manifest import manifest_sha256
    from quantkit.results import append_record, make_record
    digest = manifest_sha256(root / "m11" / "work" / "manifest.json")
    for pair in ("f16/f16", "q8_0/q8_0", "q4_0/q4_0", "q4_0/f16", "f16/q4_0"):
        k, v = pair.split("/")
        append_record(root / "m11" / "work" / "results.jsonl",
                      make_record(digest, "llm-q4_k_m.gguf", "q4_k_m", "exact_field", 0.9, "fraction", slice=f"k:{k}/v:{v}"))


def complete_work(root, tmp_path, capsys):
    """A module 11 work folder that should pass: planted measured records, real compare commands, traces, note."""
    from quantkit.estimate import cache_bytes
    from quantkit.manifest import manifest_sha256
    from quantkit.results import append_record, make_record
    plant_grid(root)
    digest = manifest_sha256(root / "m11" / "work" / "manifest.json")
    for file in ("llm-q8_0.gguf", "llm-q4_k_m.gguf"):
        for cache in ("f16", "q8_0"):
            for context in (512, 32768):
                append_record(root / "m11" / "work" / "results.jsonl",
                              make_record(digest, file, file[4:-5], "kv_cache_bytes",
                                          cache_bytes(24, 2, 64, cache, cache, context), "bytes",
                                          slice=f"ctx:{context}/k:{cache}/v:{cache}", evidence="estimated"))
    plant_quality(root)
    stem_file = root / "m11" / "work" / "llm-q4_k_m.gguf"
    make_course_gguf(stem_file)
    assert main(["compare", "--memory", "--module", "m11"]) == 0
    assert main(["compare", "--cache-quality", str(stem_file), "--module", "m11"]) == 0
    traces = root / "m11" / "work" / "traces"
    traces.mkdir(parents=True, exist_ok=True)
    for level in (1, 4):
        (traces / f"cpu-conc{level}.json").write_text(json.dumps(make_trace(16, concurrency=level, busy=level)))
        trace_file = traces / f"cpu-conc{level}.json"
        assert main(["trace", "read", str(trace_file), "--module", "m11"]) == 0
    report = root / "m11" / "work" / "report"
    report.mkdir(parents=True, exist_ok=True)
    (report / "serving-note.md").write_text("\n".join(f"## {h}\n\nSome text.\n" for h in (
        "Question", "Memory breakdown", "Which change saves more", "Cache precision and quality", "Serving trace",
        "Recommendation")))
    for step in CORE_STEPS:
        assert main(["predict", step, "--answer", "a guess"]) == 0
        assert main(["predict", step, "--observed", "what I saw"]) == 0
    capsys.readouterr()


def test_a_complete_work_folder_passes(cache_ready, tmp_path, capsys):
    complete_work(cache_ready, tmp_path, capsys)
    assert main(["check", "m11"]) == 0
    assert "PASS" in capsys.readouterr().out


def test_every_missing_part_is_named_with_the_command_that_makes_it(cache_ready, tmp_path, capsys):
    complete_work(cache_ready, tmp_path, capsys)
    work = cache_ready / "m11" / "work"
    (work / "traces" / "cpu-conc4.json").unlink()
    (work / "report" / "serving-note.md").write_text("## Question\n\ntext\n")
    (work / "report" / "memory.json").unlink()
    assert main(["check", "m11"]) == 1
    out = capsys.readouterr().out
    assert "cpu-conc4.json" in out and "Recommendation" in out and "memory.json" in out


def test_the_check_wants_the_peak_to_have_three_repetitions_and_the_estimate_to_match_the_report(cache_ready, tmp_path, capsys):
    complete_work(cache_ready, tmp_path, capsys)
    path = cache_ready / "m11" / "work" / "results.jsonl"
    rows = [json.loads(l) for l in path.read_text().splitlines()]
    for r in rows:
        if r["metric"] == "peak_rss_bytes" and r["slice"] == "ctx:512/k:f16/v:f16":
            r["stats"]["n"] = 1
        if r["metric"] == "kv_cache_bytes" and r["evidence"] == "measured" and r["slice"] == "ctx:32768/k:f16/v:f16":
            r["value"] += 4 * MIB
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert main(["check", "m11"]) == 1
    out = capsys.readouterr().out
    assert "stats.n 3" in out or "three repetitions" in out
    assert "estimate and report differ" in out


def test_the_check_wants_five_cache_pairs_in_the_quality_records(cache_ready, tmp_path, capsys):
    complete_work(cache_ready, tmp_path, capsys)
    path = cache_ready / "m11" / "work" / "results.jsonl"
    rows = [json.loads(l) for l in path.read_text().splitlines()]
    rows = [r for r in rows if not (r["metric"] == "exact_field" and r["slice"] == "k:f16/v:q4_0")]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert main(["check", "m11"]) == 1
    assert "f16/q4_0" in capsys.readouterr().out


# ---- kit task K5 (2026-12-26): readers against the real capture of 2026-12-25 (one L4, vLLM 0.35.0) -----------------------

REAL_VLLM = FIXTURES / "REAL-L4-vllm-0.35.0-bench-kv-fp8_conc-4_short.json"


def test_the_vllm_bench_reader_reads_the_real_file_and_takes_the_version_from_its_top_level(trace_ready, capsys):
    from quantkit.trace import read_vllm_bench
    import shutil
    copy = REAL_VLLM.with_name("kv-fp8_conc-4_short.json")
    shutil.copy(REAL_VLLM, copy)
    try:
        trace = read_vllm_bench(copy)
    finally:
        copy.unlink()
    assert trace["runtime"]["version"] == "0.35.0"
    assert trace["kv_label"] == "fp8" and trace["kind_label"] == "short" and trace["concurrency"] == 4
    assert trace["model"] == "Qwen/Qwen2.5-7B-Instruct"
    assert len(trace["requests"]) == 6 and all(r["status"] == "ok" for r in trace["requests"])
    assert trace["requests"][0]["output_tokens"] == 128 and trace["requests"][0]["token_gaps_ms"]


def test_the_manifest_summary_reads_the_cells_as_the_post_script_writes_them(tmp_path):
    folder = tmp_path / "vllm-l4"
    folder.mkdir()
    (folder / "manifest.json").write_text(json.dumps({
        "gpu": "g", "driver": "d", "cuda": "13.0.96", "vllm": "0.35.0", "torch": "2.14.0", "model": "m", "revision": "r",
        "kv_cache_dtypes": ["auto", "fp8"], "cache_budget": "4G",
        "cells": {"kv-fp8_conc-32_long": {"cache": "fp8", "concurrency": 32, "kind": "long", "requests": 120, "errors": 0}}}))
    from quantkit.trace import manifest_lines
    lines, _ = manifest_lines(folder)
    cell = [l for l in lines if "kv-fp8_conc-32_long" in l]
    assert len(cell) == 1 and "long prompts" in cell[0] and "concurrency 32" in cell[0] and "cache fp8" in cell[0] and "120 requests" in cell[0]
