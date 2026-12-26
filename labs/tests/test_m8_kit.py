"""Kit additions first used in module 8: GGUF files, the extraction scorer, llama.cpp measurements, the
decoding block of the manifest, the failure example and the shared GGUF builder.

No test downloads anything or needs llama.cpp or a model. GGUF files are written here with `gguf.GGUFWriter`.
The llama.cpp programs are replaced by small scripts placed first on PATH in a temporary folder, and the parsers
read text captured from real runs (labs/tests/fixtures/m8/, copied from planning/modules/m8/probes/out/).
One integration test runs only when a model file from labs/m8/work/ already exists.
"""

import json
import re
from pathlib import Path

import pytest

from quantkit.cli import main
from quantkit.data import invoices

LABS = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).parent / "fixtures" / "m8"
BANNED = re.compile(r"\b(rung|spine|shape)\b", re.IGNORECASE)
GOLD3 = {"invoice": "INV-9062", "amount": "240.75", "currency": "EUR", "due_date": "2026-03-13"}


def _replies(name):
    """{id: reply text} from a captured reply file (real model output)."""
    return {r["id"]: r["reply"] for r in map(json.loads, (FIXTURES / f"replies-{name}.jsonl").read_text().splitlines())}


# ---- the invoice set and the scorer ---------------------------------------------------------------------

def test_invoice_set_has_24_messages_each_with_gold_and_a_template():
    rows = invoices().load_messages()
    assert len(rows) == 24 and [r["id"] for r in rows] == list(range(1, 25))
    assert all(set(r["gold"]) == {"invoice", "amount", "currency", "due_date"} for r in rows)
    assert {r["template"] for r in rows} >= {"reminder", "statement"}
    assert len({r["template"] for r in rows}) == 6


def test_flat_fenced_reply_scores_four_of_four():
    s = invoices().score_reply(_replies("f16")[2], invoices().load_messages()[1]["gold"])
    assert s["flags"] == dict.fromkeys(GOLD3, True) and s["reason"] is None


def test_thousands_separator_and_currency_sign_fail_amount_with_reason_value():
    gold = invoices().load_messages()[4]["gold"]              # id 5: "$12,900.75" copied into the reply
    s = invoices().score_reply(_replies("q5_k_m")[5], gold)
    assert s["flags"]["amount"] is False and s["flags"]["invoice"] is True
    assert s["reason"] == "value" and "amount" in s["detail"]


def test_amount_is_compared_as_a_number_when_it_is_a_number_or_a_plain_numeric_string():
    score = lambda amount: invoices().score_reply(json.dumps({**GOLD3, "amount": amount}), GOLD3)["flags"]["amount"]
    assert score(240.75) and score("240.75") and score("240.750")
    assert not score("240,75") and not score("+240.75") and not score("€240.75") and not score(True)


def test_nested_reply_scores_zero_of_four_with_reason_nested_and_four_of_four_unwrapped():
    s = invoices().score_reply(_replies("q5_k_m")[3], GOLD3)
    assert not any(s["flags"].values()) and s["reason"] == "nested"
    assert all(s["unwrapped"].values())
    assert "invoice" in s["detail"]                                     # names where the values sit


def test_values_right_but_under_the_wrong_keys_is_nested_and_unwrapped_finds_them():
    wrong = json.dumps({"result": {"invoice": "INV-9062", "amount": 240.75, "currency": "EUR",
                                   "due_date": "2026-03-13"}})
    s = invoices().score_reply(wrong, GOLD3)
    assert s["reason"] == "nested" and not any(s["flags"].values()) and all(s["unwrapped"].values())
    assert "result" in s["detail"]


def test_renamed_key_is_missing_key():
    s = invoices().score_reply(json.dumps({"invoice": "INV-9062", "total": 240.75, "currency": "EUR",
                                           "due_date": "2026-03-13"}), GOLD3)
    assert s["reason"] == "missing-key" and s["flags"]["amount"] is False and s["flags"]["invoice"] is True
    assert "amount" in s["detail"] and "total" in s["detail"]


def test_reply_that_does_not_parse_is_not_json_and_scores_zero():
    for text in ('{"INV-9062", "EUR"}', "I cannot read that message.", "", '["INV-9062"]', '{"invoice": '):
        s = invoices().score_reply(text, GOLD3)
        assert s["reason"] == "not-json" and not any(s["flags"].values()), text


def test_first_object_is_read_and_braces_inside_strings_do_not_end_it():
    text = 'Here you go:\n```json\n{"invoice": "INV-9062}", "amount": 240.75, "currency": "EUR", "due_date": "2026-03-13"}\n```\nDone {x}'
    s = invoices().score_reply(text, GOLD3)
    assert s["flags"]["amount"] and s["flags"]["invoice"] is False and s["reason"] == "value"


def test_every_captured_failure_has_a_reason_from_the_four_allowed():
    rows = {r["id"]: r for r in invoices().load_messages()}
    seen = set()
    for name in ("f16", "q5_k_m", "q2_k", "q4_k_m"):
        for i, text in _replies(name).items():
            s = invoices().score_reply(text, rows[i]["gold"])
            assert (s["reason"] is None) == all(s["flags"].values())
            seen.add(s["reason"])
    assert seen == {None, "value", "nested", "not-json"}


def test_scores_agree_with_the_probe_run_on_the_same_replies():
    """Probe 8 counted 89 of 96 fields for F16 and Q4_K_M and 63 for Q5_K_M, 90 of 96 unwrapped (out/16, out/31)."""
    rows = invoices().load_messages()
    total = lambda name, key: sum(sum(invoices().score_reply(_replies(name)[r["id"]], r["gold"])[key].values())
                                  for r in rows)
    assert total("f16", "flags") == 89 and total("q4_k_m", "flags") == 89 and total("q5_k_m", "flags") == 63
    unwrapped = lambda name: sum(sum((invoices().score_reply(_replies(name)[r["id"]], r["gold"])["unwrapped"]
                                      or invoices().score_reply(_replies(name)[r["id"]], r["gold"])["flags"]).values())
                                 for r in rows)
    assert unwrapped("q5_k_m") == 90


def test_summary_counts_fields_records_slices_and_reasons():
    rows = invoices().load_messages()
    scored = [{"id": r["id"], "template": r["template"], **invoices().score_reply(_replies("q5_k_m")[r["id"]], r["gold"])}
              for r in rows]
    s = invoices().summarize(scored)
    assert (s["fields_correct"], s["fields_total"], s["records_correct"], s["records_total"]) == (63, 96, 12, 24)
    assert s["by_field"].keys() == GOLD3.keys() and s["unwrapped"] == pytest.approx(90 / 96)
    assert s["reasons"] == {"nested": 7, "value": 5}
    assert min(s["by_template"], key=s["by_template"].get) in ("reminder", "statement")
    assert s["overall"] == pytest.approx(63 / 96)


def test_the_scoring_rules_are_printed_in_the_command_help(capsys):
    with pytest.raises(SystemExit):
        main(["measure", "extraction", "--help"])
    out = capsys.readouterr().out
    for word in ("value", "nested", "missing-key", "not-json", "unwrapped", "code fence"):
        assert word in out


# ---- GGUF files written by the tests ---------------------------------------------------------------------

import hashlib
import subprocess
import sys

import gguf
import numpy as np

CHAT_TEMPLATE = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
BLOCK = {"Q8_0": (32, 34), "Q5_0": (32, 22), "Q4_K": (256, 144), "Q6_K": (256, 210)}      # values, bytes per block


def _raw(kind, rows, row_length):
    values, size = BLOCK[kind]
    assert row_length % values == 0
    return np.zeros((rows, row_length // values * size), np.uint8), getattr(gguf.GGMLQuantizationType, kind)


def make_gguf(path, *, sampling=True, template=CHAT_TEMPLATE, matrices=None):
    """A small GGUF file in the layout of the course model: an F32 norm, an F16 matrix with 256-value rows,
    a Q8_0 matrix with 896-value rows, and a role that holds two types (ffn_down: Q6_K once, Q4_K once)."""
    writer = gguf.GGUFWriter(str(path), "qwen2")
    writer.add_block_count(2)
    writer.add_context_length(4096)
    writer.add_embedding_length(896)
    writer.add_head_count(14)
    writer.add_head_count_kv(2)
    writer.add_file_type(gguf.LlamaFileType.MOSTLY_Q8_0)
    writer.add_tokenizer_model("gpt2")
    writer.add_token_list(["a", "b", "c", "d", "e"])
    if template is not None:
        writer.add_chat_template(template)
    if sampling:
        writer.add_uint32("general.sampling.top_k", 20)
        writer.add_float32("general.sampling.top_p", 0.8)
        writer.add_float32("general.sampling.temp", 0.7)
        writer.add_float32("general.sampling.penalty_repeat", 1.1)
    writer.add_tensor("blk.0.attn_norm.weight", np.ones(8, np.float32))
    writer.add_tensor("blk.0.ffn_up.weight", np.zeros((4, 256), np.float16))
    for name, kind, rows, length in (matrices or [("token_embd.weight", "Q8_0", 4, 896),
                                                   ("blk.0.attn_q.weight", "Q8_0", 2, 896),
                                                   ("blk.0.ffn_down.weight", "Q6_K", 2, 256),
                                                   ("blk.1.ffn_down.weight", "Q4_K", 2, 256)]):
        data, dtype = _raw(kind, rows, length)
        writer.add_tensor(name, data, raw_dtype=dtype)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return Path(path)


@pytest.fixture
def gguf_file(tmp_path):
    return make_gguf(tmp_path / "toy-q8_0.gguf")


def test_read_gguf_reports_counts_types_and_metadata(gguf_file):
    from quantkit.measure.gguf_info import read_gguf
    info = read_gguf(gguf_file)
    assert info["version"] == 3 and info["tensor_count"] == 6 and info["architecture"] == "qwen2"
    assert (info["block_count"], info["context_length"], info["embedding_length"]) == (2, 4096, 896)
    assert (info["head_count"], info["head_count_kv"]) == (14, 2)
    assert info["tokenizer_model"] == "gpt2" and info["token_count"] == 5 and info["file_type"] == 7
    assert info["chat_template_sha256"] == hashlib.sha256(CHAT_TEMPLATE.encode()).hexdigest()
    types = {t["name"]: t["type"] for t in info["tensors"]}
    assert types["blk.0.attn_norm.weight"] == "F32" and types["blk.0.ffn_up.weight"] == "F16"
    assert types["token_embd.weight"] == "Q8_0" and types["blk.1.ffn_down.weight"] == "Q4_K"


def test_tensor_element_counts_are_the_logical_sizes(gguf_file):
    from quantkit.measure.gguf_info import read_gguf
    elements = {t["name"]: t["elements"] for t in read_gguf(gguf_file)["tensors"]}
    assert elements["token_embd.weight"] == 4 * 896 and elements["blk.0.ffn_up.weight"] == 4 * 256
    assert elements["blk.0.attn_norm.weight"] == 8


def test_bits_per_weight_is_whole_file_bytes_over_elements_and_tensor_bytes_over_elements(gguf_file):
    from quantkit.measure.gguf_info import bits_per_weight, read_gguf
    info = read_gguf(gguf_file)
    elements = 8 + 4 * 256 + 4 * 896 + 2 * 896 + 2 * 256 + 2 * 256
    tensor_bytes = 8 * 4 + 4 * 256 * 2 + (4 + 2) * 28 * 34 + 2 * 210 + 2 * 144
    size = gguf_file.stat().st_size
    whole, weights = bits_per_weight(info)
    assert whole == pytest.approx(size * 8 / elements, abs=1e-9)
    assert weights == pytest.approx(tensor_bytes * 8 / elements, abs=1e-9)
    assert whole > weights


def test_roles_group_blocks_and_list_every_type_a_role_uses(gguf_file):
    from quantkit.measure.gguf_info import by_role, read_gguf
    roles = {r["role"]: r["types"] for r in by_role(read_gguf(gguf_file)["tensors"])}
    assert roles["ffn_down.weight"] == {"Q6_K": 1, "Q4_K": 1}
    assert roles["token_embd.weight"] == {"Q8_0": 1} and roles["attn_norm.weight"] == {"F32": 1}


def test_rows_that_are_not_a_multiple_of_256_count_the_32_value_types_only(tmp_path):
    """Q8_0 is always 32-value blocks, by the recipe's choice; the count is of tensors a K-type could not take."""
    from quantkit.measure.gguf_info import read_gguf, unaligned_rows
    path = make_gguf(tmp_path / "fallback.gguf", matrices=[
        ("token_embd.weight", "Q8_0", 4, 896), ("blk.0.attn_q.weight", "Q5_0", 2, 896),
        ("blk.0.attn_k.weight", "Q5_0", 2, 896), ("blk.0.ffn_down.weight", "Q4_K", 2, 256)])
    count, length = unaligned_rows(read_gguf(path)["tensors"])
    assert (count, length) == (2, {896})                                  # not the Q8_0 matrix, F16, F32 or Q4_K


def test_a_file_that_is_not_gguf_is_refused(tmp_path):
    from quantkit.measure.gguf_info import read_gguf
    from quantkit.pins import KitError
    bad = tmp_path / "x.gguf"
    bad.write_bytes(b"not a model at all")
    with pytest.raises(KitError, match="not a GGUF file"):
        read_gguf(bad)


def test_qk_gguf_prints_the_summary_and_the_sampling_defaults_only_when_the_keys_exist(gguf_file, tmp_path, capsys):
    assert main(["gguf", str(gguf_file)]) == 0
    out = capsys.readouterr().out
    assert "tensors 6" in out and "qwen2" in out and "896" in out and "gpt2" in out
    assert "sampling defaults stored in the file: temp 0.7, top_k 20, top_p 0.8, repeat penalty 1.1" in out
    assert hashlib.sha256(CHAT_TEMPLATE.encode()).hexdigest()[:12] in out
    plain = make_gguf(tmp_path / "plain.gguf", sampling=False)
    assert main(["gguf", str(plain)]) == 0
    assert "sampling defaults" not in capsys.readouterr().out


def test_qk_gguf_by_role_prints_both_types_of_a_role(gguf_file, capsys):
    assert main(["gguf", str(gguf_file), "--by-role"]) == 0
    line = next(l for l in capsys.readouterr().out.splitlines() if "ffn_down.weight" in l)
    assert "Q6_K" in line and "Q4_K" in line


def test_qk_gguf_json_prints_one_object(gguf_file, capsys):
    assert main(["gguf", str(gguf_file), "--json", "--by-role"]) == 0
    out = capsys.readouterr().out
    obj = json.loads(out)
    assert obj["tensor_count"] == 6 and obj["architecture"] == "qwen2" and obj["roles"] and obj["sampling"]["top_k"] == 20
    assert "tensors" not in obj or isinstance(obj["tensors"], list)


def test_qk_gguf_on_a_file_that_is_not_gguf_exits_2(tmp_path, capsys):
    bad = tmp_path / "x.gguf"
    bad.write_bytes(b"nope")
    assert main(["gguf", str(bad)]) == 2
    assert "not a GGUF file" in capsys.readouterr().err
    assert main(["gguf", str(tmp_path / "missing.gguf")]) == 2


# ---- fake llama.cpp programs, and a labs tree for module 8 ----------------------------------------------

LLAMA_VERSION_TEXT = "version: 1.2.0 (build 13368, commit 7b923e60a)\nbuilt with AppleClang 21 for Darwin arm64\n"


def fake_program(folder, name, body):
    """Write an executable Python script `name` into `folder`; its body is the text after the shebang line."""
    path = Path(folder) / name
    path.write_text(f"#!{sys.executable}\n{body}")
    path.chmod(0o755)
    return path


def put_on_path(monkeypatch, folder):
    import os
    monkeypatch.setenv("PATH", f"{folder}{os.pathsep}{os.environ['PATH']}")


@pytest.fixture
def llama_bin(tmp_path, monkeypatch):
    """A folder first on PATH with a fake `llama-cli` that prints the version of a pinned build."""
    folder = tmp_path / "bin"
    folder.mkdir()
    fake_program(folder, "llama-cli", f"import sys\nsys.stderr.write({LLAMA_VERSION_TEXT!r})\n")
    put_on_path(monkeypatch, folder)
    return folder


@pytest.fixture
def m8_labs(labs_root, monkeypatch, llama_bin):
    monkeypatch.chdir(labs_root)
    (labs_root / "m8").mkdir()
    pins = json.loads((labs_root / "pins.json").read_text())
    pins["tools"] = {"llama.cpp": {"version": "1.2.0", "probe": "llama-cli --version", "from": "m8"}}
    pins["models"]["qwen2.5-0.5b-instruct"] = {"repo": "Qwen/Qwen2.5-0.5B-Instruct", "revision": "7" * 40,
                                               "licence": "apache-2.0"}
    pins["datasets"]["invoices"] = {"source": "test", "revision": "1" * 64}
    (labs_root / "pins.json").write_text(json.dumps(pins))
    return labs_root


def init_m8(*extra, runtime="llama.cpp"):
    return main(["manifest", "init", "--module", "m8", "--model", "qwen2.5-0.5b-instruct", "--data", "invoices",
                 "--test-split", "all", "--test-count", "24", "--runtime", runtime, "--device-id", "test-machine",
                 "--threads", "4", *extra])


def manifest_of(root):
    return json.loads((root / "m8" / "work" / "manifest.json").read_text())


def records_of(root):
    path = root / "m8" / "work" / "results.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []


# ---- the manifest: decoding block, llama.cpp version, architecture -------------------------------------

def test_manifest_for_llama_cpp_has_a_decoding_block_with_the_course_settings(m8_labs, capsys):
    assert init_m8("--context", "2048", "--temperature", "0", "--max-tokens", "96", "--load-mode", "none") == 0
    m = manifest_of(m8_labs)
    assert m["decoding"] == {"temperature": 0.0, "seed": 451, "top_k": None, "top_p": None, "max_tokens": 96,
                             "context": 2048, "load_mode": "none", "chat_template": "from-gguf",
                             "chat_template_sha256": None}
    assert m["protocol"]["threads"] == 4


def test_the_decoding_block_has_defaults_when_no_option_is_given(m8_labs):
    assert init_m8() == 0
    d = manifest_of(m8_labs)["decoding"]
    assert (d["temperature"], d["seed"], d["max_tokens"], d["context"], d["load_mode"]) == (0.0, 451, 96, 2048, "none")


def test_the_decoding_block_is_null_for_every_other_runtime(m8_labs):
    assert init_m8(runtime="onnxruntime") == 0
    assert manifest_of(m8_labs)["decoding"] is None


def test_decoding_options_without_llama_cpp_are_refused(m8_labs, capsys):
    assert init_m8("--context", "512", runtime="onnxruntime") == 2
    assert "llama.cpp" in capsys.readouterr().err


def test_the_manifest_records_the_facts_that_explain_a_difference_between_machines(m8_labs):
    import platform
    assert init_m8() == 0
    m = manifest_of(m8_labs)
    assert m["runtime"]["name"] == "llama.cpp" and m["runtime"]["version"] == "1.2.0"
    assert m["runtime"]["build"] == "build 13368, commit 7b923e60a"
    assert m["device"]["arch"] == platform.machine() and m["protocol"]["threads"] == 4
    assert m["decoding"]["seed"] == 451 and m["decoding"]["temperature"] == 0.0


def test_from_gguf_fills_parameters_and_the_template_hash_from_the_file(m8_labs, tmp_path):
    path = make_gguf(tmp_path / "f.gguf")
    assert init_m8("--from-gguf", str(path)) == 0
    m = manifest_of(m8_labs)
    assert m["model"]["parameters"] == 8 + 4 * 256 + 4 * 896 + 2 * 896 + 2 * 256 + 2 * 256
    assert m["decoding"]["chat_template_sha256"] == hashlib.sha256(CHAT_TEMPLATE.encode()).hexdigest()


def test_from_gguf_with_no_chat_template_records_none(m8_labs, tmp_path):
    path = make_gguf(tmp_path / "f.gguf", template=None)
    assert init_m8("--from-gguf", str(path)) == 0
    assert manifest_of(m8_labs)["decoding"]["chat_template_sha256"] is None


def test_llama_cpp_runtime_without_the_program_exits_2(m8_labs, monkeypatch, capsys):
    monkeypatch.setenv("PATH", str(m8_labs))             # nothing on PATH
    assert init_m8() == 2
    assert "llama-cli" in capsys.readouterr().err


def test_a_load_mode_other_than_none_or_mmap_is_refused(m8_labs, capsys):
    assert init_m8("--load-mode", "lazy") == 2


def test_an_older_manifest_without_the_new_keys_still_validates():
    from quantkit.schemas import validate
    old = {"schema": "manifest/1", "module": "m7", "created": "2026-12-01T00:00:00Z",
           "model": {"key": "cnn", "repo": "r", "revision": "0" * 64, "parameters": None},
           "data": {"key": "d", "revision": None, "calibration": None, "tuning": None, "test": None},
           "runtime": {"name": "onnxruntime", "version": "1.0", "provider": None},
           "device": {"id": "x", "class": "cpu", "cpu": "c", "cores": 1, "ram_bytes": 1, "accelerator": None, "os": "o"},
           "protocol": {"threads": 1, "batch": 1, "sequence_lengths": None, "warmup": 1, "repetitions": 1, "seed": 451}}
    assert validate("manifest", old) == []


def test_the_version_is_parsed_from_the_program_output():
    from quantkit.measure.llama import parse_llama_version
    assert parse_llama_version(LLAMA_VERSION_TEXT) == {"version": "1.2.0", "build": "build 13368, commit 7b923e60a"}
    assert parse_llama_version("nothing useful") is None


def test_pins_prints_the_llama_cpp_version_and_warns_when_it_differs_from_the_pin(m8_labs, capsys, monkeypatch):
    assert main(["pins", "--module", "m8"]) == 0
    out = capsys.readouterr().out
    assert "llama.cpp 1.2.0 (pinned 1.2.0)" in out and "warning" not in out.lower()
    pins = json.loads((m8_labs / "pins.json").read_text())
    pins["tools"]["llama.cpp"]["version"] = "1.1.0"
    (m8_labs / "pins.json").write_text(json.dumps(pins))
    assert main(["pins", "--module", "m8"]) == 0                       # a different version is a warning, not an error
    out = capsys.readouterr().out
    assert "llama.cpp 1.2.0 (pinned 1.1.0)" in out and "warning" in out.lower() and "byte" in out.lower()


def test_pins_without_llama_cpp_still_exits_2_for_module_8(m8_labs, monkeypatch, capsys):
    monkeypatch.setenv("PATH", str(m8_labs))
    assert main(["pins", "--module", "m8"]) == 2


# ---- qk measure size on a GGUF file --------------------------------------------------------------------

def _elements_of(path):
    from quantkit.measure.gguf_info import read_gguf, total_elements
    return total_elements(read_gguf(path)["tensors"])


def test_size_of_a_gguf_records_file_bytes_and_bits_per_weight(m8_labs, tmp_path, capsys):
    assert init_m8() == 0
    path = make_gguf(tmp_path / "llm-q8_0.gguf")
    assert main(["measure", "size", str(path), "--module", "m8", "--precision", "q8_0"]) == 0
    got = {r["metric"]: r for r in records_of(m8_labs)}
    assert got["file_bytes"]["value"] == path.stat().st_size and got["file_bytes"]["unit"] == "bytes"
    bpw = got["bits_per_weight"]
    assert bpw["unit"] == "bits" and bpw["evidence"] == "measured"
    assert bpw["value"] == pytest.approx(path.stat().st_size * 8 / _elements_of(path), abs=1e-9)
    assert got["file_bytes"]["artifact"]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    out = capsys.readouterr().out
    assert f"{bpw['value']:.2f}" in out and "weights only" in out


def test_size_by_dtype_prints_types_and_the_unaligned_row_line(m8_labs, tmp_path, capsys):
    assert init_m8() == 0
    path = make_gguf(tmp_path / "llm-q5_k_m.gguf", matrices=[
        ("token_embd.weight", "Q8_0", 4, 896), ("blk.0.attn_q.weight", "Q5_0", 2, 896),
        ("blk.0.attn_k.weight", "Q5_0", 2, 896), ("blk.0.ffn_down.weight", "Q4_K", 2, 256)])
    assert main(["measure", "size", str(path), "--module", "m8", "--precision", "q5_k_m", "--by-dtype"]) == 0
    out = capsys.readouterr().out
    assert "Q5_0" in out and "Q8_0" in out and "F32" in out and "F16" in out and "Q4_K" in out
    assert "tensors whose rows are not a multiple of 256: 2 (row length 896)" in out


def test_size_by_dtype_reports_zero_unaligned_rows_for_a_file_without_fallbacks(m8_labs, tmp_path, capsys):
    assert init_m8() == 0
    path = make_gguf(tmp_path / "llm-q8_0.gguf")
    assert main(["measure", "size", str(path), "--module", "m8", "--precision", "q8_0", "--by-dtype"]) == 0
    assert "tensors whose rows are not a multiple of 256: 0" in capsys.readouterr().out


def test_precision_labels_for_the_new_recipes_are_accepted(m8_labs, tmp_path):
    assert init_m8() == 0
    path = make_gguf(tmp_path / "x.gguf")
    for label in ("q6_k", "q3_k_m", "q2_k", "f16", "q4_k_m"):
        assert main(["measure", "size", str(path), "--module", "m8", "--precision", label]) == 0


def test_size_of_a_file_named_gguf_that_is_not_gguf_exits_2(m8_labs, tmp_path, capsys):
    assert init_m8() == 0
    bad = tmp_path / "bad.gguf"
    bad.write_bytes(b"junk")
    assert main(["measure", "size", str(bad), "--module", "m8", "--precision", "q8_0"]) == 2
    assert "not a GGUF file" in capsys.readouterr().err


# ---- qk measure speed -----------------------------------------------------------------------------------

def bench_json(prompt, gen, **extra):
    """`llama-bench -o json` output as a list of two objects (a prompt test and a generation test)."""
    common = {"build_commit": "7b923e60a", "build_number": 13368, "cpu_info": "Test CPU", "gpu_info": "none",
              "backends": "CPU", "n_threads": 4, **extra}
    return [{**common, "n_prompt": 128, "n_gen": 0, **prompt}, {**common, "n_prompt": 0, "n_gen": 32, **gen}]


def fake_bench(folder, payload, *, code=0, text=None):
    """A `llama-bench` that records its arguments in <folder>/bench-args.json and prints `payload` as JSON."""
    body = ("import json, sys\n"
            f"json.dump(sys.argv[1:], open({str(folder / 'bench-args.json')!r}, 'w'))\n"
            f"sys.stdout.write({(text if text is not None else json.dumps(payload))!r})\n"
            f"sys.exit({code})\n")
    return fake_program(folder, "llama-bench", body)


SAMPLES = bench_json({"avg_ts": 286.6, "stddev_ts": 30.0, "samples_ts": [300.0, 310.0, 250.0]},
                     {"avg_ts": 31.0, "stddev_ts": 1.0, "samples_ts": [30.0, 32.0, 31.0]})


def test_speed_records_the_median_of_the_samples_with_their_spread(m8_labs, llama_bin, tmp_path, capsys):
    assert init_m8() == 0
    fake_bench(llama_bin, SAMPLES)
    gguf_path = make_gguf(tmp_path / "llm-q8_0.gguf")
    assert main(["measure", "speed", str(gguf_path), "--module", "m8", "--precision", "q8_0"]) == 0
    got = {r["metric"]: r for r in records_of(m8_labs)}
    prompt, gen = got["prompt_tokens_per_s"], got["gen_tokens_per_s"]
    assert (prompt["value"], prompt["slice"], prompt["unit"]) == (300.0, "prompt:128", "tokens/s")
    assert (gen["value"], gen["slice"]) == (31.0, "gen:32")
    assert prompt["stats"] == {"n": 3, "median": 300.0, "p95": None, "min": 250.0, "max": 310.0,
                               "stdev": pytest.approx(np.std([300.0, 310.0, 250.0]))}
    assert prompt["evidence"] == "measured" and gen["evidence"] == "measured"
    assert "Test CPU" in prompt["note"] and "7b923e60a" in prompt["note"]
    out = capsys.readouterr().out
    assert "300.0" in out and "±" in out and "differ between machines and between runs" in out
    assert "test-machine" in out


def test_speed_runs_llama_bench_with_the_manifest_threads_and_no_gpu(m8_labs, llama_bin, tmp_path):
    assert init_m8() == 0
    fake_bench(llama_bin, SAMPLES)
    path = make_gguf(tmp_path / "llm-q8_0.gguf")
    assert main(["measure", "speed", str(path), "--module", "m8", "--precision", "q8_0"]) == 0
    args = json.loads((llama_bin / "bench-args.json").read_text())
    assert args == ["-m", str(path), "-p", "128", "-n", "32", "-t", "4", "-dev", "none", "-r", "3", "-o", "json"]


def test_speed_without_samples_uses_the_mean_and_says_so(m8_labs, llama_bin, tmp_path):
    """Values from the CSV of probe 11 (out/21-bench.out, F16): avg_ts and stddev_ts only."""
    assert init_m8() == 0
    fake_bench(llama_bin, bench_json({"avg_ts": 308.634390, "stddev_ts": 35.722185},
                                     {"avg_ts": 31.258686, "stddev_ts": 0.633736}))
    path = make_gguf(tmp_path / "llm-f16.gguf")
    assert main(["measure", "speed", str(path), "--module", "m8", "--precision", "f16"]) == 0
    prompt = next(r for r in records_of(m8_labs) if r["metric"] == "prompt_tokens_per_s")
    assert prompt["value"] == pytest.approx(308.634390) and prompt["stats"] is None
    assert "mean" in prompt["note"] and "35.72" in prompt["note"]


def test_speed_without_llama_bench_exits_2_and_records_nothing(m8_labs, tmp_path, monkeypatch, capsys):
    assert init_m8() == 0
    path = make_gguf(tmp_path / "llm-q8_0.gguf")
    monkeypatch.setenv("PATH", str(tmp_path))
    assert main(["measure", "speed", str(path), "--module", "m8", "--precision", "q8_0"]) == 2
    assert "llama-bench" in capsys.readouterr().err and records_of(m8_labs) == []


def test_speed_when_llama_bench_fails_or_prints_nonsense_exits_2(m8_labs, llama_bin, tmp_path, capsys):
    assert init_m8() == 0
    path = make_gguf(tmp_path / "llm-q8_0.gguf")
    fake_bench(llama_bin, None, code=3, text="")
    assert main(["measure", "speed", str(path), "--module", "m8", "--precision", "q8_0"]) == 2
    fake_bench(llama_bin, None, text="this is not json")
    assert main(["measure", "speed", str(path), "--module", "m8", "--precision", "q8_0"]) == 2
    fake_bench(llama_bin, [{"n_prompt": 0, "n_gen": 32, "avg_ts": 1.0}])             # no prompt test in the output
    assert main(["measure", "speed", str(path), "--module", "m8", "--precision", "q8_0"]) == 2
    assert records_of(m8_labs) == []


def test_speed_never_writes_a_simulated_record(m8_labs, llama_bin, tmp_path):
    assert init_m8() == 0
    fake_bench(llama_bin, SAMPLES)
    path = make_gguf(tmp_path / "llm-q8_0.gguf")
    assert main(["measure", "speed", str(path), "--module", "m8", "--precision", "q8_0"]) == 0
    from quantkit.schemas import validate
    assert all(r["evidence"] != "simulated" and validate("result", r) == [] for r in records_of(m8_labs))


# ---- qk measure perplexity ------------------------------------------------------------------------------

PPL_TEXT = (FIXTURES / "perplexity-f16.txt").read_text()          # a real run: out/12-ppl-f16.out


def fake_perplexity(folder, text, code=0):
    body = ("import json, sys\n"
            f"json.dump(sys.argv[1:], open({str(folder / 'ppl-args.json')!r}, 'w'))\n"
            f"sys.stderr.write({text!r})\n"
            f"sys.exit({code})\n")
    return fake_program(folder, "llama-perplexity", body)


def test_the_final_estimate_is_parsed_from_the_captured_output():
    from quantkit.measure.llama import parse_perplexity
    assert parse_perplexity(PPL_TEXT) == (13.7568, 0.38939)
    assert parse_perplexity("[1]9.6594,[2]13.3329\n") is None


def test_perplexity_records_the_value_and_prints_the_uncertainty_beside_it(m8_labs, llama_bin, tmp_path, capsys):
    assert init_m8() == 0
    fake_perplexity(llama_bin, PPL_TEXT)
    text = tmp_path / "wiki.test.raw"
    text.write_text("held-out text")
    path = make_gguf(tmp_path / "llm-f16.gguf")
    assert main(["measure", "perplexity", str(path), "--module", "m8", "--precision", "f16", "--text", str(text),
                 "--chunks", "40", "--context", "512"]) == 0
    record = next(r for r in records_of(m8_labs) if r["metric"] == "perplexity")
    assert record["value"] == 13.7568 and record["unit"] == "ppl" and record["stats"] is None
    assert record["note"] == "±0.38939, 40 chunks of 512 tokens" and record["evidence"] == "measured"
    assert "13.7568 ± 0.38939" in capsys.readouterr().out
    assert json.loads((llama_bin / "ppl-args.json").read_text()) == [
        "-m", str(path), "-f", str(text), "-c", "512", "--chunks", "40", "-t", "4", "-dev", "none"]


def test_perplexity_without_a_final_line_exits_2_and_records_nothing(m8_labs, llama_bin, tmp_path, capsys):
    assert init_m8() == 0
    fake_perplexity(llama_bin, "perplexity: calculating over 40 chunks\n[1]9.6594\n")
    text = tmp_path / "t.raw"
    text.write_text("x")
    path = make_gguf(tmp_path / "llm-f16.gguf")
    assert main(["measure", "perplexity", str(path), "--module", "m8", "--precision", "f16", "--text", str(text)]) == 2
    assert "Final estimate" in capsys.readouterr().err and records_of(m8_labs) == []


def test_perplexity_needs_the_text_file_and_the_program(m8_labs, llama_bin, tmp_path, monkeypatch):
    assert init_m8() == 0
    path = make_gguf(tmp_path / "llm-f16.gguf")
    assert main(["measure", "perplexity", str(path), "--module", "m8", "--precision", "f16",
                 "--text", str(tmp_path / "missing.raw")]) == 2
    text = tmp_path / "t.raw"
    text.write_text("x")
    monkeypatch.setenv("PATH", str(tmp_path))
    assert main(["measure", "perplexity", str(path), "--module", "m8", "--precision", "f16", "--text", str(text)]) == 2


# ---- qk measure extraction (with a fake llama-server) --------------------------------------------------

FAKE_SERVER = r'''
import json, os, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
args = sys.argv[1:]
folder = {folder!r}
port = int(args[args.index("--port") + 1])
open(folder + "/server.pid", "w").write(str(os.getpid()))
json.dump(args, open(folder + "/server-args.json", "w"))
json.dump(sorted(os.environ), open(folder + "/server-env-keys.json", "w"))          # names only, never values
replies = json.load(open(folder + "/server-replies.json"))
mode = open(folder + "/server-mode.txt").read().strip() if os.path.exists(folder + "/server-mode.txt") else "ok"
if mode == "die":
    sys.stderr.write("error: failed to load model\n")
    sys.exit(1)

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{{"status": "ok"}}')
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with open(folder + "/server-requests.jsonl", "a") as f:
            f.write(json.dumps(body) + "\n")
        reply = replies.get(body["messages"][-1]["content"])
        if reply is None:
            self.send_response(500)
            self.end_headers()
            return
        data = json.dumps({{"choices": [{{"message": {{"role": "assistant", "content": reply}}}}]}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(data)

HTTPServer(("127.0.0.1", port), Handler).serve_forever()
'''


def fake_server(folder, replies_by_text, mode="ok"):
    fake_program(folder, "llama-server", FAKE_SERVER.format(folder=str(folder)))
    (folder / "server-replies.json").write_text(json.dumps(replies_by_text))
    (folder / "server-mode.txt").write_text(mode)


def messages_file(tmp_path, ids=(2, 3, 5)):
    """Three real invoice messages (ids 2, 3 and 5), written as the message file the command reads."""
    rows = [r for r in invoices().load_messages() if r["id"] in ids]
    path = tmp_path / "three.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path, rows


def replies_for(rows, name):
    texts = _replies(name)
    return {r["text"]: texts[r["id"]] for r in rows}


def run_extraction(tmp_path, precision, *extra, name="llm-q5_k_m.gguf", ids=(2, 3, 5)):
    path = make_gguf(tmp_path / name)
    messages, rows = messages_file(tmp_path, ids)
    code = main(["measure", "extraction", str(path), "--module", "m8", "--precision", precision,
                 "--messages", str(messages), *extra])
    return code, path, rows


def server_gone(folder):
    import os
    import time
    pid = int((folder / "server.pid").read_text())
    for _ in range(50):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.1)
    return False


@pytest.fixture
def served(m8_labs, llama_bin, tmp_path):
    assert init_m8("--context", "1024") == 0
    _, rows = messages_file(tmp_path)
    fake_server(llama_bin, replies_for(rows, "q5_k_m"))
    return m8_labs


def test_extraction_scores_the_replies_and_records_overall_and_slices(served, llama_bin, tmp_path, capsys):
    code, path, rows = run_extraction(tmp_path, "q5_k_m")
    assert code == 0
    got = {(r["metric"], r["slice"]): r for r in records_of(served)}
    # ids 2 (flat, 4 of 4), 3 (nested, 0 of 4) and 5 (value: "$12,900.75", 3 of 4) from the captured Q5_K_M replies
    assert got[("exact_field", None)]["value"] == pytest.approx(7 / 12) and got[("exact_field", None)]["unit"] == "fraction"
    assert got[("exact_field", "field:amount")]["value"] == pytest.approx(1 / 3)
    assert got[("exact_field", "field:invoice")]["value"] == pytest.approx(2 / 3)
    assert got[("exact_field", "template:reminder")]["value"] == 0.0
    assert got[("exact_field", "template:please-pay")]["value"] == 1.0
    assert got[("exact_field", "unwrapped")]["value"] == pytest.approx(11 / 12)
    assert "diagnostic" in got[("exact_field", "unwrapped")]["note"]
    assert got[("exact_field", None)]["artifact"]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    out = capsys.readouterr().out
    assert "fields correct 7/12 = 0.5833, records 1/3" in out


def test_every_failing_record_prints_and_stores_a_visible_reason(served, llama_bin, tmp_path, capsys):
    code, path, rows = run_extraction(tmp_path, "q5_k_m")
    out = capsys.readouterr().out
    assert "nested" in out and "value" in out
    nested_line = next(l for l in out.splitlines() if "id 3" in l)
    assert "nested" in nested_line and "under 'invoice'" in nested_line
    assert "id 5" in out and "amount got" in out
    stored = [json.loads(l) for l in (served / "m8" / "work" / "replies" / "llm-q5_k_m.jsonl").read_text().splitlines()]
    assert [r["id"] for r in stored] == [2, 3, 5]
    assert all((r["reason"] is None) == all(r["flags"].values()) for r in stored)
    assert all(r["reason"] and r["detail"] for r in stored if r["reason"])
    assert {"id", "reply", "flags", "reason", "text", "template", "detail"} <= set(stored[0])


def test_the_server_gets_the_fixed_settings_and_the_fixed_prompt(served, llama_bin, tmp_path):
    code, path, rows = run_extraction(tmp_path, "q5_k_m")
    assert code == 0
    args = json.loads((llama_bin / "server-args.json").read_text())
    assert args[:2] == ["-m", str(path)]
    pairs = dict(zip(args[2::2], args[3::2]))
    assert pairs["-c"] == "1024" and pairs["-t"] == "4" and pairs["-dev"] == "none"
    assert pairs["--temp"] == "0.0" and pairs["--seed"] == "451" and pairs["-np"] == "1" and int(pairs["--port"]) > 0
    requests = [json.loads(l) for l in (llama_bin / "server-requests.jsonl").read_text().splitlines()]
    assert len(requests) == 3
    first = requests[0]
    assert first["messages"][0] == {"role": "system", "content": invoices().SYSTEM}
    assert first["messages"][1]["content"] == rows[0]["text"]
    assert (first["temperature"], first["seed"], first["max_tokens"], first["cache_prompt"]) == (0.0, 451, 96, False)


def test_the_server_gets_a_scrubbed_environment(served, llama_bin, tmp_path, monkeypatch):
    monkeypatch.setenv("QK_TEST_SECRET", "not-for-the-server")
    code, _, _ = run_extraction(tmp_path, "q5_k_m")
    assert code == 0
    keys = json.loads((llama_bin / "server-env-keys.json").read_text())
    assert "QK_TEST_SECRET" not in keys and "PATH" in keys and "HOME" in keys


def test_the_server_is_gone_after_the_command(served, llama_bin, tmp_path):
    code, _, _ = run_extraction(tmp_path, "q5_k_m")
    assert code == 0 and server_gone(llama_bin)


def test_a_failed_request_exits_2_stops_the_server_and_records_nothing(m8_labs, llama_bin, tmp_path, capsys):
    assert init_m8() == 0
    _, rows = messages_file(tmp_path)
    fake_server(llama_bin, {rows[0]["text"]: "{}", rows[1]["text"]: None})          # the second request gets HTTP 500
    code, _, _ = run_extraction(tmp_path, "q5_k_m")
    assert code == 2 and "record 3" in capsys.readouterr().err
    assert server_gone(llama_bin) and records_of(m8_labs) == []
    assert not (m8_labs / "m8" / "work" / "replies").exists() or not list((m8_labs / "m8" / "work" / "replies").iterdir())


def test_a_server_that_dies_while_loading_exits_2_with_its_last_line(m8_labs, llama_bin, tmp_path, capsys):
    assert init_m8() == 0
    fake_server(llama_bin, {}, mode="die")
    code, _, _ = run_extraction(tmp_path, "q5_k_m", "--startup-timeout", "20")
    err = capsys.readouterr().err
    assert code == 2 and "llama-server stopped" in err and "failed to load model" in err


def test_extraction_without_llama_server_or_a_decoding_block_exits_2(m8_labs, llama_bin, tmp_path, monkeypatch, capsys):
    assert init_m8(runtime="onnxruntime") == 0
    fake_server(llama_bin, {})
    assert run_extraction(tmp_path, "q5_k_m")[0] == 2
    assert "decoding" in capsys.readouterr().err
    assert init_m8() == 0
    monkeypatch.setenv("PATH", str(tmp_path))
    assert run_extraction(tmp_path, "q5_k_m")[0] == 2
    assert "llama-server" in capsys.readouterr().err


def test_fields_at_least_exits_1_below_the_threshold_and_still_records(served, llama_bin, tmp_path, capsys):
    code, _, _ = run_extraction(tmp_path, "q5_k_m", "--fields-at-least", "0.9")
    assert code == 1 and any(r["metric"] == "exact_field" for r in records_of(served))
    assert run_extraction(tmp_path, "q5_k_m", "--fields-at-least", "0.5")[0] == 0


def test_new_failures_against_the_f16_replies_are_listed(m8_labs, llama_bin, tmp_path, capsys):
    assert init_m8() == 0
    messages, rows = messages_file(tmp_path)
    fake_server(llama_bin, replies_for(rows, "f16"))
    assert run_extraction(tmp_path, "f16", name="llm-f16.gguf")[0] == 0
    first = capsys.readouterr().out
    assert "new failures against" not in first                         # the baseline itself
    fake_server(llama_bin, replies_for(rows, "q5_k_m"))
    assert run_extraction(tmp_path, "q5_k_m")[0] == 0
    assert "new failures against f16: 3\n" in capsys.readouterr().out + "\n"      # id 5 fails for F16 too


def test_with_no_f16_replies_the_new_failure_line_is_left_out(served, llama_bin, tmp_path, capsys):
    assert run_extraction(tmp_path, "q5_k_m")[0] == 0
    assert "new failures" not in capsys.readouterr().out


# ---- qk compare for GGUF files and --failure-example -----------------------------------------------------

@pytest.fixture
def two_files(m8_labs, llama_bin, tmp_path, capsys):
    """F16 and Q5_K_M files with size, speed and extraction records, replies for ids 2, 3 and 5."""
    assert init_m8() == 0
    fake_bench(llama_bin, SAMPLES)
    messages, rows = messages_file(tmp_path)
    paths = {}
    for stem, name in (("f16", "f16"), ("q5_k_m", "q5_k_m")):
        fake_server(llama_bin, replies_for(rows, name))
        paths[stem] = make_gguf(tmp_path / f"llm-{stem}.gguf")
        assert main(["measure", "extraction", str(paths[stem]), "--module", "m8", "--precision", stem,
                     "--messages", str(messages)]) == 0
        assert main(["measure", "size", str(paths[stem]), "--module", "m8", "--precision", stem]) == 0
        assert main(["measure", "speed", str(paths[stem]), "--module", "m8", "--precision", stem]) == 0
        append_peak(m8_labs, stem, paths[stem])
    capsys.readouterr()
    return paths


def append_peak(root, precision, path):
    from quantkit.manifest import manifest_sha256
    from quantkit.results import append_record, make_record
    digest = manifest_sha256(root / "m8" / "work" / "manifest.json")
    append_record(root / "m8" / "work" / "results.jsonl",
                  make_record(digest, path.name, precision, "peak_rss_bytes", 123456789, "bytes"))


def compare(two_files, *extra):
    return main(["compare", str(two_files["f16"]), str(two_files["q5_k_m"]), "--module", "m8", *extra])


def test_compare_joins_the_llm_metrics_and_names_the_worst_template(m8_labs, two_files, capsys):
    assert compare(two_files) == 0
    out = capsys.readouterr().out
    comparison = json.loads((m8_labs / "m8" / "work" / "report" / "comparison.json").read_text())
    rows = {(r["artifact"], r["metric"], r["slice"]): r for r in comparison["rows"]}
    candidate = "llm-q5_k_m.gguf"
    for metric in ("file_bytes", "bits_per_weight", "peak_rss_bytes"):
        assert (candidate, metric, None) in rows
    assert (candidate, "prompt_tokens_per_s", "prompt:128") in rows and (candidate, "gen_tokens_per_s", "gen:32") in rows
    overall, unwrapped = rows[(candidate, "exact_field", None)], rows[(candidate, "exact_field", "unwrapped")]
    assert overall["value"] == pytest.approx(7 / 12) and overall["delta_vs_baseline"] == pytest.approx(7 / 12 - 11 / 12)
    assert unwrapped["value"] == pytest.approx(11 / 12)
    assert (candidate, "exact_field", "template:reminder") in rows                  # the worst template of this file
    assert "worst template" in out and "reminder" in out and "unwrapped" in out
    assert "failure_example" not in comparison


def test_failure_example_has_the_contract_keys_plus_a_reason(m8_labs, two_files, capsys):
    assert compare(two_files, "--failure-example", "3:llm-q5_k_m.gguf") == 0
    example = json.loads((m8_labs / "m8" / "work" / "report" / "comparison.json").read_text())["failure_example"]
    assert set(example) == {"input", "baseline_output", "candidate_output", "reason", "why_it_matters"}
    _, rows = messages_file(m8_labs / "m8")
    assert example["input"] == rows[1]["text"]
    assert example["baseline_output"] == _replies("f16")[3] and example["candidate_output"] == _replies("q5_k_m")[3]
    assert example["reason"] == "nested"
    assert 'reply["amount"]' in example["why_it_matters"] and "every value is right" in example["why_it_matters"]


def test_the_why_text_follows_the_reason(m8_labs, two_files):
    from quantkit.measure.extraction import why_it_matters
    assert "every value is right" in why_it_matters("nested", True)
    assert "every value is right" not in why_it_matters("nested", False)
    assert "differs" in why_it_matters("value", False)
    assert "absent or renamed" in why_it_matters("missing-key", False)
    assert "does not parse" in why_it_matters("not-json", False)


def test_failure_example_for_a_record_that_is_correct_exits_2(m8_labs, two_files, capsys):
    assert compare(two_files, "--failure-example", "2:llm-q5_k_m.gguf") == 2
    assert "record 2 is correct for llm-q5_k_m.gguf; pick a failing record" in capsys.readouterr().err
    assert not (m8_labs / "m8" / "work" / "report" / "comparison.json").exists()


def test_failure_example_with_an_unknown_record_or_artifact_or_form_exits_2(m8_labs, two_files, capsys):
    for bad in ("99:llm-q5_k_m.gguf", "3:other.gguf", "three", "x:llm-q5_k_m.gguf"):
        assert compare(two_files, "--failure-example", bad) == 2, bad


def test_failure_example_for_the_baseline_itself_is_refused(m8_labs, two_files):
    assert compare(two_files, "--failure-example", "3:llm-f16.gguf") == 2


# ---- predictions and `qk check m8` ---------------------------------------------------------------------

def test_m8_prediction_steps_exist_and_two_are_required():
    from quantkit.predictions import STEPS, steps_for
    assert steps_for("m8") == ["m8-q4-bytes", "m8-q5-vs-q4"]
    assert STEPS["m8-ppl-order"]["optional"] and STEPS["m8-mmap"]["optional"]
    assert "494,032,768" in STEPS["m8-q4-bytes"]["question"] and "Q4_K_M" in STEPS["m8-q4-bytes"]["question"]
    assert not any(BANNED.search(STEPS[s]["question"]) for s in STEPS if s.startswith("m8-"))


@pytest.fixture
def full_work(m8_labs, tmp_path):
    """A module 8 work folder with everything `qk check m8` needs, written by hand."""
    from quantkit.manifest import manifest_sha256
    from quantkit.results import append_record, make_record
    assert init_m8() == 0
    work = m8_labs / "m8" / "work"
    digest = manifest_sha256(work / "manifest.json")
    stems = ("f16", "q8_0", "q5_k_m", "q4_k_m")
    for stem in stems:
        name = f"llm-{stem}.gguf"
        for metric, unit, value, slice_ in (("file_bytes", "bytes", 1000, None), ("bits_per_weight", "bits", 8.0, None),
                                            ("peak_rss_bytes", "bytes", 2000, None),
                                            ("prompt_tokens_per_s", "tokens/s", 5.0, "prompt:128"),
                                            ("gen_tokens_per_s", "tokens/s", 5.0, "gen:32"),
                                            ("exact_field", "fraction", 0.9, None)):
            append_record(work / "results.jsonl", make_record(digest, name, stem, metric, value, unit, slice=slice_))
        (work / "replies").mkdir(exist_ok=True)
        (work / "replies" / f"llm-{stem}.jsonl").write_text(json.dumps(
            {"id": 1, "text": "t", "template": "re", "reply": "{}", "flags": {"invoice": False}, "reason": "value",
             "detail": "x", "unwrapped": None}) + "\n")
    (work / "report").mkdir()
    (work / "report" / "comparison.json").write_text(json.dumps(
        {"schema": "comparison/1", "baseline": "llm-f16.gguf", "candidates": [], "rows": [],
         "failure_example": {"input": "t", "baseline_output": "a", "candidate_output": "b", "reason": "nested",
                             "why_it_matters": "w"}}))
    for step in ("m8-q4-bytes", "m8-q5-vs-q4"):
        assert main(["predict", step, "--answer", "a guess"]) == 0
    return work


def test_check_m8_passes_with_everything_in_place(full_work, capsys):
    assert main(["check", "m8"]) == 0
    out = capsys.readouterr().out
    assert "PASS" in out and "replies" in out and "comparison" in out


def problems_of(work):
    from quantkit.check import check_work
    return check_work(work, "m8")


def test_check_m8_wants_a_decoding_block(full_work):
    manifest = json.loads((full_work / "manifest.json").read_text())
    manifest["decoding"] = None
    (full_work / "manifest.json").write_text(json.dumps(manifest))
    problems = problems_of(full_work)
    assert any("decoding" in p and "llama.cpp" in p for p in problems)


@pytest.mark.parametrize("metric", ["bits_per_weight", "peak_rss_bytes", "prompt_tokens_per_s", "gen_tokens_per_s",
                                    "exact_field"])
def test_check_m8_wants_each_metric_for_four_artifacts(full_work, metric):
    lines = [json.loads(l) for l in (full_work / "results.jsonl").read_text().splitlines()]
    kept = [r for r in lines if not (r["metric"] == metric and r["artifact"]["name"] == "llm-q4_k_m.gguf")]
    (full_work / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in kept))
    problems = problems_of(full_work)
    assert any(metric in p and "four" in p and "found 3" in p for p in problems), problems


def test_check_m8_wants_four_reply_files_with_a_reason_on_every_failing_record(full_work):
    (full_work / "replies" / "llm-q4_k_m.jsonl").unlink()
    assert any("replies" in p and "four" in p for p in problems_of(full_work))
    (full_work / "replies" / "llm-q4_k_m.jsonl").write_text(json.dumps(
        {"id": 1, "reply": "{}", "flags": {"invoice": False}, "reason": None}) + "\n")
    assert any("llm-q4_k_m.jsonl" in p and "reason" in p for p in problems_of(full_work))


def test_check_m8_wants_a_comparison_with_a_failure_example(full_work):
    path = full_work / "report" / "comparison.json"
    data = json.loads(path.read_text())
    del data["failure_example"]
    path.write_text(json.dumps(data))
    assert any("failure_example" in p for p in problems_of(full_work))
    path.unlink()
    assert any("comparison.json" in p and "missing" in p for p in problems_of(full_work))


def test_check_m8_wants_both_core_predictions(full_work):
    (full_work / "predictions.jsonl").unlink()
    problems = problems_of(full_work)
    assert any("m8-q4-bytes" in p for p in problems) and any("m8-q5-vs-q4" in p for p in problems)


# ---- one integration test, only when a model file from labs/m8/work/ already exists -----------------------

REAL_FILE = LABS / "m8" / "work" / "llm-q4_k_m.gguf"


@pytest.mark.skipif(not REAL_FILE.is_file(), reason="labs/m8/work/llm-q4_k_m.gguf has not been built")
def test_a_real_gguf_file_is_read_without_asserting_any_machine_specific_number(capsys):
    from quantkit.measure.gguf_info import bits_per_weight, by_role, read_gguf
    info = read_gguf(REAL_FILE)
    assert info["architecture"] == "qwen2" and info["tensor_count"] == 290 and info["embedding_length"] == 896
    whole, weights = bits_per_weight(info)
    assert 0 < weights < whole < 16
    assert any(row["role"] == "ffn_down.weight" and len(row["types"]) >= 1 for row in by_role(info["tensors"]))
    assert main(["gguf", str(REAL_FILE), "--by-role"]) == 0


def test_speed_parser_reads_a_real_llama_bench_1_2_0_capture():
    """tests/fixtures/m8/llama-bench-1.2.0.json is the unedited `llama-bench -o json` stdout (Apple M4, -dev none, -r 3)."""
    from quantkit.measure.llama import parse_bench
    rows = parse_bench((FIXTURES / "llama-bench-1.2.0.json").read_text())
    assert [r["metric"] for r in rows] == ["prompt_tokens_per_s", "gen_tokens_per_s"]
    assert [r["slice"] for r in rows] == ["prompt:128", "gen:32"]
    assert rows[0]["value"] == 196.572 and rows[1]["value"] == 45.4646   # medians of the three samples
    assert all(r["stats"]["n"] == 3 and not r["mean"] for r in rows)
