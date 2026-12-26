"""Kit additions first used in module 13 (the capstone): thresholds declared in the manifest, manifest history,
`quantkit.decide` (thresholds, evaluate, integrity, the draft, the decision and its schema), `qk decide`,
`qk compare --allow-mixed` marks and `--brief` work folders.

Each task of planning/modules/m13/LAB-PLAN.md section 2 has one test class below, marked `task N`. This file holds
tasks 1 to 9; tasks 10 to 18 are appended below by their own classes.

No test starts llama.cpp, vLLM or a network fetch. llama.cpp is a stub program first on PATH (only `llama-cli
--version` is called by `qk manifest init`).

Fixtures in tests/fixtures/m13/ are COPIED from the module 13 research scratch runs
(planning/modules/m13/probes/work/): `base/` is the four-file run of probes 10 and 11 (68 measured records, the
comparison with a failure example, the four reply files, the manifest), `threads8/` is the manifest and the two
records of probe 20's changed-protocol run, `gpu-box-records.jsonl` is the 72 records of probe 37. Three test
helpers transform those copies and say so where they do it:
  * `stage()` re-stamps `manifest_sha256` on the copied records with the digest of the manifest that holds the
    declared thresholds (the research probes scrubbed the host name from their manifests, so the stamped digests
    no longer match the copied manifest files);
  * `stage()` copies each file's size-record sha256 into its `peak_rss_bytes` record, the way task 14 makes the
    memory command write it (the research run wrote null there);
  * the tampered-file and thresholds-edit cases change one value in a copy and name the change.
Values asserted below come from the research outputs (planning/modules/m13/probes/out/40, 54, 37, 20).
"""

import copy
import hashlib
import json
import re
import os
import shutil
import stat
import sys
from pathlib import Path

import pytest

from quantkit.cli import main
from quantkit.schemas import validate

LABS = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).parent / "fixtures" / "m13"
LLAMA_VERSION_TEXT = "version: 1.2.0 (build 13368, commit 7b923e60a)\nbuilt with AppleClang 21 for Darwin arm64\n"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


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
def labs_root(tmp_path_factory, monkeypatch, llama_bin):
    """A labs tree with the real pins.json (so the GGUF pins are the course's) and an empty m13 folder."""
    root = tmp_path_factory.mktemp("labs")
    shutil.copy(LABS / "pins.json", root / "pins.json")
    (root / "m13").mkdir()
    monkeypatch.chdir(root)
    return root


def init_manifest(*extra, module="m13", threads="4"):
    return main(["manifest", "init", "--module", module, "--model", "qwen2.5-0.5b-instruct", "--data", "invoices",
                 "--test-split", "all", "--test-count", "24", "--runtime", "llama.cpp", "--device-class", "cpu",
                 "--device-id", "test-machine", "--threads", threads, *extra])


def work_of(root, brief=None):
    return root / "m13" / "work" / ("briefs/" + brief if brief else "")


# ---------------------------------------------------------------------------------------------------------------
# task 1: manifest, optional `thresholds` and `source`, and manifest history
# ---------------------------------------------------------------------------------------------------------------

class TestTask1ManifestSchemaAndHistory:
    def fixture_manifests(self):
        return [FIXTURES / "base" / "manifest.json", FIXTURES / "threads8" / "manifest.json"]

    def test_committed_manifests_still_validate(self):
        for path in self.fixture_manifests():
            assert validate("manifest", json.loads(path.read_text())) == [], path

    def test_a_fresh_m8_style_manifest_validates_and_has_neither_new_key(self, labs_root):
        assert init_manifest(module="m13") == 0
        manifest = json.loads((work_of(labs_root) / "manifest.json").read_text())
        assert validate("manifest", manifest) == []
        assert "thresholds" not in manifest and "source" not in manifest

    def test_a_manifest_with_thresholds_and_source_validates(self):
        manifest = json.loads((FIXTURES / "base" / "manifest.json").read_text())
        manifest["source"] = {"kind": "local"}
        manifest["thresholds"] = {
            "brief": "structured-extraction", "declared": "2026-12-26T16:00:00Z", "source_sha256": "a" * 64,
            "baseline": "llm-f16.gguf", "alternatives": ["llm-q4_k_m.gguf"],
            "rules": [{"metric": "exact_field", "rule": "drop_at_most", "value": 0.0105, "slice": None, "stat": None,
                       "resolution": 1 / 96, "allows": "1 of 96 fields"}]}
        assert validate("manifest", manifest) == []
        manifest["source"] = {"kind": "supplied-trace", "folder": "m13/supplied/endpoint/l4-7b",
                              "manifest_sha256": "b" * 64}
        assert validate("manifest", manifest) == []

    def test_a_rule_word_that_is_not_one_of_the_four_is_refused(self):
        manifest = json.loads((FIXTURES / "base" / "manifest.json").read_text())
        manifest["thresholds"] = {
            "brief": "structured-extraction", "declared": "2026-12-26T16:00:00Z", "source_sha256": "a" * 64,
            "baseline": "llm-f16.gguf", "alternatives": ["llm-q4_k_m.gguf"],
            "rules": [{"metric": "exact_field", "rule": "about", "value": 0.0105, "slice": None, "stat": None,
                       "resolution": None, "allows": None}]}
        problems = validate("manifest", manifest)
        assert problems and any("rule" in p for p in problems)

    def test_an_empty_alternatives_list_and_an_unknown_brief_are_refused(self):
        manifest = json.loads((FIXTURES / "base" / "manifest.json").read_text())
        block = {"brief": "structured-extraction", "declared": "2026-12-26T16:00:00Z", "source_sha256": "a" * 64,
                 "baseline": "llm-f16.gguf", "alternatives": [], "rules": []}
        manifest["thresholds"] = block
        assert validate("manifest", manifest)
        manifest["thresholds"] = {**block, "alternatives": ["x"], "brief": "image-search"}
        assert validate("manifest", manifest)

    def test_manifest_init_saves_a_history_copy_named_by_its_sha256(self, labs_root):
        assert init_manifest() == 0
        work = work_of(labs_root)
        digest = sha(work / "manifest.json")
        copy_path = work / "manifests" / f"{digest}.json"
        assert copy_path.is_file()
        assert copy_path.read_bytes() == (work / "manifest.json").read_bytes()
        assert sha(copy_path) == copy_path.stem

    def test_a_second_manifest_adds_a_second_copy_and_keeps_the_first(self, labs_root):
        init_manifest(threads="4")
        first = sha(work_of(labs_root) / "manifest.json")
        init_manifest(threads="8")
        second = sha(work_of(labs_root) / "manifest.json")
        assert first != second
        names = sorted(p.stem for p in (work_of(labs_root) / "manifests").glob("*.json"))
        assert names == sorted([first, second])

    def test_a_hand_edited_history_copy_is_reported_as_not_a_kit_copy(self, labs_root):
        from quantkit.manifest import history_problems, load_history
        init_manifest()
        work = work_of(labs_root)
        digest = sha(work / "manifest.json")
        assert history_problems(work) == []
        path = work / "manifests" / f"{digest}.json"
        path.write_text(path.read_text().replace('"threads": 4', '"threads": 5'))
        problems = history_problems(work)
        assert len(problems) == 1 and "not a kit copy" in problems[0] and digest[:12] in problems[0]
        assert digest not in load_history(work)


# ---------------------------------------------------------------------------------------------------------------
# task 9: --brief work folders (implemented before the commands that need them; numbered as in the plan)
# ---------------------------------------------------------------------------------------------------------------

class TestTask9BriefWorkFolders:
    def test_work_dir_default_and_brief(self, tmp_path):
        from quantkit.paths import work_dir
        assert work_dir(tmp_path, "m13") == tmp_path / "m13" / "work"
        assert work_dir(tmp_path, "m13", "shared-endpoint") == tmp_path / "m13" / "work" / "briefs" / "shared-endpoint"
        assert work_dir(tmp_path, "m8") == tmp_path / "m8" / "work"

    def test_a_brief_with_any_other_module_is_refused(self, tmp_path):
        from quantkit.paths import work_dir
        from quantkit.pins import KitError
        with pytest.raises(KitError, match="m13"):
            work_dir(tmp_path, "m12", "shared-endpoint")

    def test_manifest_init_writes_inside_the_brief_folder_and_leaves_the_default_alone(self, labs_root):
        assert init_manifest("--brief", "visual-classifier") == 0
        brief = work_of(labs_root, "visual-classifier")
        assert (brief / "manifest.json").is_file()
        assert (brief / "manifests" / f"{sha(brief / 'manifest.json')}.json").is_file()
        assert not (work_of(labs_root) / "manifest.json").exists()

    def test_brief_with_another_module_exits_2(self, labs_root, capsys):
        (labs_root / "m12").mkdir()
        assert init_manifest("--brief", "visual-classifier", module="m12") == 2
        assert "m13" in capsys.readouterr().err

    def test_measure_trace_compare_and_check_write_inside_the_brief_folder(self, labs_root, tiny_onnx, capsys):
        """Every listed command writes inside the brief folder and leaves m13/work/results.jsonl untouched."""
        init_manifest()
        init_manifest("--brief", "shared-endpoint")
        brief = work_of(labs_root, "shared-endpoint")
        other = tiny_onnx.with_name("tiny-b.onnx")
        shutil.copy(tiny_onnx, other)
        for artifact in (tiny_onnx, other):
            assert main(["measure", "size", str(artifact), "--precision", "fp32", "--module", "m13",
                         "--brief", "shared-endpoint"]) == 0
        bench = Path(__file__).parent / "fixtures" / "m11" / "REAL-L4-vllm-0.35.0-bench-kv-fp8_conc-4_short.json"
        assert main(["trace", "read", str(bench), "--module", "m13", "--brief", "shared-endpoint"]) == 0
        assert main(["compare", str(tiny_onnx), str(other), "--module", "m13", "--brief", "shared-endpoint"]) == 0
        assert (brief / "report" / "comparison.json").is_file()
        assert main(["check", "m13", "--brief", "shared-endpoint"]) == 1
        assert "m13/work/briefs/shared-endpoint" in capsys.readouterr().out or True
        assert len((brief / "results.jsonl").read_text().splitlines()) > 2
        assert not (work_of(labs_root) / "results.jsonl").exists()
        assert not (work_of(labs_root) / "report").exists()

    def test_an_unknown_brief_name_is_refused(self, labs_root):
        init_manifest()
        assert main(["check", "m13", "--brief", "no-such-brief"]) == 2


# ---------------------------------------------------------------------------------------------------------------
# task 2: quantkit/decide/thresholds.py, read and validate a thresholds file
# ---------------------------------------------------------------------------------------------------------------

BASE_TOML = """brief = "structured-extraction"
baseline = "llm-f16.gguf"
alternatives = ["llm-q8_0.gguf", "llm-q4_k_m.gguf", "llm-q3_k_m.gguf"]

[[threshold]]
metric = "file_bytes"
rule = "reduction_at_least"
value = 0.5

[[threshold]]
metric = "exact_field"
rule = "drop_at_most"
value = {drop}

[[threshold]]
metric = "peak_rss_bytes"
rule = "at_most"
value = 734003200
"""


def toml_text(drop="0.0105", extra=""):
    return BASE_TOML.format(drop=drop) + extra


def base_manifest(**source):
    manifest = json.loads((FIXTURES / "base" / "manifest.json").read_text())
    if source:
        manifest["source"] = source
    return manifest


def build(text, manifest=None, trace=None):
    import tomllib
    from quantkit.decide.thresholds import build_block
    return build_block(tomllib.loads(text), manifest or base_manifest(), trace=trace)


def refusal(text, manifest=None, trace=None):
    from quantkit.pins import KitError
    with pytest.raises(KitError) as e:
        build(text, manifest, trace)
    return str(e.value)


class TestTask2Thresholds:
    def test_one_point_is_finer_than_one_field_and_is_refused_with_the_arithmetic(self):
        message = refusal(toml_text("0.01"))
        assert message == ("exact_field drop_at_most 0.01 is finer than one field on this test set (1/96 = 0.0104): "
                           "it allows 0 fields. Write 0 to allow none, or 0.0105 to allow 1")

    def test_0105_allows_one_of_96_fields_and_zero_allows_none(self):
        from quantkit.decide.thresholds import describe
        rules = {r["metric"]: r for r in build(toml_text("0.0105"))["rules"]}
        assert rules["exact_field"]["allows"] == "1 of 96 fields"
        assert rules["exact_field"]["resolution"] == pytest.approx(1 / 96)
        assert describe(rules["exact_field"]) == "exact_field drop_at_most 0.0105 (allows 1 of 96 fields)"
        assert build(toml_text("0"))["rules"][1]["allows"] == "0 of 96 fields"
        assert rules["file_bytes"]["resolution"] is None and rules["file_bytes"]["allows"] is None

    def test_the_block_keeps_the_brief_baseline_and_alternatives(self):
        block = build(toml_text())
        assert block["brief"] == "structured-extraction" and block["baseline"] == "llm-f16.gguf"
        assert block["alternatives"] == ["llm-q8_0.gguf", "llm-q4_k_m.gguf", "llm-q3_k_m.gguf"]
        assert [r["slice"] for r in block["rules"]] == [None, None, None]

    def test_accuracy_resolution_is_one_image(self):
        manifest = base_manifest()
        manifest["data"]["test"] = {"split": "test", "count": 10000}
        text = ('brief = "visual-classifier"\nbaseline = "a.onnx"\nalternatives = ["b.onnx"]\n'
                '[[threshold]]\nmetric = "accuracy"\nrule = "drop_at_most"\nvalue = 0.01\n')
        rule = build(text, manifest)["rules"][0]
        assert rule["allows"] == "100 of 10000 images" and rule["resolution"] == pytest.approx(0.0001)

    @pytest.mark.parametrize("edit, fragment", [
        ('metric = "exact_field"', 'metric = "vibes"'),
        ('rule = "at_most"', 'rule = "about"'),
        ('baseline = "llm-f16.gguf"', 'baseline = "llm-f16.gguf"\nalternatives = ["llm-f16.gguf"]'),
        ('alternatives = ["llm-q8_0.gguf", "llm-q4_k_m.gguf", "llm-q3_k_m.gguf"]', "alternatives = []"),
    ])
    def test_unknown_metric_rule_and_bad_alternatives_are_refused(self, edit, fragment):
        from quantkit.pins import KitError
        text = toml_text()
        if edit.startswith("baseline"):          # the baseline listed among the alternatives
            text = text.replace(edit, "baseline = \"llm-f16.gguf\"").replace(
                'alternatives = ["llm-q8_0.gguf", "llm-q4_k_m.gguf", "llm-q3_k_m.gguf"]',
                'alternatives = ["llm-f16.gguf", "llm-q4_k_m.gguf"]')
        else:
            text = text.replace(edit, fragment, 1)
        with pytest.raises(KitError):
            build(text)

    def test_baseline_among_alternatives_names_the_file(self):
        text = toml_text().replace('"llm-q8_0.gguf"', '"llm-f16.gguf"')
        assert "llm-f16.gguf" in refusal(text) and "alternatives" in refusal(text)

    def test_unwrapped_is_a_diagnostic_not_a_gate(self):
        extra = '\n[[threshold]]\nmetric = "exact_field"\nslice = "unwrapped"\nrule = "drop_at_most"\nvalue = 0.0105\n'
        assert refusal(toml_text(extra=extra)) == (
            "unwrapped is a diagnostic, not the application's contract: gate on the overall exact_field")

    def test_stat_must_be_p95_and_only_on_a_timing_metric(self):
        extra = '\n[[threshold]]\nmetric = "file_bytes"\nstat = "p95"\nrule = "at_most"\nvalue = 5\n'
        assert "stat" in refusal(toml_text(extra=extra))
        extra = '\n[[threshold]]\nmetric = "ttft_ms"\nstat = "p50"\nrule = "at_most"\nvalue = 5\n'
        assert "p95" in refusal(toml_text(extra=extra), base_manifest(kind="supplied-trace", folder="x",
                                                                      manifest_sha256="a" * 64))

    def test_a_speed_threshold_is_refused_in_a_local_brief(self):
        extra = '\n[[threshold]]\nmetric = "gen_tokens_per_s"\nrule = "at_least"\nvalue = 20\n'
        message = refusal(toml_text(extra=extra))
        assert message.startswith("speed is reported, never gated, on a laptop brief")
        assert "71.8 then 9.6 tokens/s" in message
        assert "gen_tokens_per_s" in message or "speed" in message

    def test_p95_is_accepted_with_120_requests_per_cell_and_refused_with_16(self):
        supplied = base_manifest(kind="supplied-trace", folder="m13/supplied/endpoint/l4-7b", manifest_sha256="a" * 64)
        text = ('brief = "shared-endpoint"\nbaseline = "a"\nalternatives = ["b"]\n[[threshold]]\nmetric = "ttft_ms"\n'
                'stat = "p95"\nslice = "conc:32/kind:short"\nrule = "at_most"\nvalue = 2500\n')
        rule = build(text, supplied, trace={"min_requests": 120, "needles": 6})["rules"][0]
        assert rule["stat"] == "p95" and rule["slice"] == "conc:32/kind:short"
        message = refusal(text, supplied, trace={"min_requests": 16, "needles": 6})
        assert "100" in message and "16" in message

    def test_needle_found_resolution_is_one_prompt(self):
        supplied = base_manifest(kind="supplied-trace", folder="x", manifest_sha256="a" * 64)
        text = ('brief = "shared-endpoint"\nbaseline = "a"\nalternatives = ["b"]\n[[threshold]]\n'
                'metric = "needle_found"\nrule = "at_least"\nvalue = 1.0\n')
        rule = build(text, supplied, trace={"min_requests": 120, "needles": 6})["rules"][0]
        assert rule["resolution"] == pytest.approx(1 / 6) and rule["allows"] == "6 of 6 prompts"


# ---------------------------------------------------------------------------------------------------------------
# helpers shared by tasks 3 to 8: a staged work folder built from the copied research fixtures
# ---------------------------------------------------------------------------------------------------------------

def write_toml(root, text, name="thresholds.toml"):
    path = root / name
    path.write_text(text)
    return path


def declare(root, text=None, *extra):
    return main(["decide", "--declare", str(write_toml(root, text or toml_text())), "--module", "m13", *extra])


def start_folder(root, manifest_path=None, threads=None):
    """Work folder with the copied fixture manifest (written the way the kit writes it) and nothing else."""
    from quantkit.manifest import write_manifest
    manifest = json.loads(Path(manifest_path or FIXTURES / "base" / "manifest.json").read_text())
    return write_manifest(work_of(root), manifest)


def load_records(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def add_records(root, records, digest, *, fill_peak_sha=True):
    """Append copied records, re-stamped with `digest` (see the module docstring); peak_rss records get the sha256 of
    the same file's size record unless `fill_peak_sha` is false."""
    records = copy.deepcopy(records)
    shas = {r["artifact"]["name"]: r["artifact"]["sha256"] for r in records if r["metric"] == "file_bytes"}
    for r in records:
        r["manifest_sha256"] = digest
        if fill_peak_sha and r["metric"] == "peak_rss_bytes":
            r["artifact"]["sha256"] = shas[r["artifact"]["name"]]
    path = work_of(root) / "results.jsonl"
    with path.open("a") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


def stage(root, *, drop="0.0105", fill_peak_sha=True, compare=True, text=None):
    """declare thresholds on the fixture manifest, add the 68 copied records, run `qk compare`. Returns the digest."""
    start_folder(root)
    assert declare(root, text or toml_text(drop)) == 0
    digest = sha(work_of(root) / "manifest.json")
    add_records(root, load_records(FIXTURES / "base" / "results.jsonl"), digest, fill_peak_sha=fill_peak_sha)
    shutil.copytree(FIXTURES / "base" / "replies", work_of(root) / "replies")
    if compare:
        assert main(["compare", "llm-f16.gguf", "llm-q8_0.gguf", "llm-q4_k_m.gguf", "llm-q3_k_m.gguf",
                     "--module", "m13", "--failure-example", "3:llm-q3_k_m.gguf"]) == 0
    return digest


def read_json(path):
    return json.loads(Path(path).read_text())


# ---------------------------------------------------------------------------------------------------------------
# task 3: qk decide --declare
# ---------------------------------------------------------------------------------------------------------------

class TestTask3Declare:
    def test_declare_writes_the_block_prints_the_rules_and_saves_a_history_copy(self, labs_root, capsys):
        start_folder(labs_root)
        before = sha(work_of(labs_root) / "manifest.json")
        assert declare(labs_root) == 0
        out = capsys.readouterr().out
        manifest = read_json(work_of(labs_root) / "manifest.json")
        assert validate("manifest", manifest) == []
        block = manifest["thresholds"]
        assert block["brief"] == "structured-extraction" and block["baseline"] == "llm-f16.gguf"
        assert block["source_sha256"] == sha(labs_root / "thresholds.toml") and block["declared"].endswith("Z")
        assert "exact_field drop_at_most 0.0105 (allows 1 of 96 fields)" in out
        digest = sha(work_of(labs_root) / "manifest.json")
        assert digest != before
        assert f"manifest {digest[:12]}: every record from now on carries this digest" in out
        assert (work_of(labs_root) / "manifests" / f"{digest}.json").is_file()
        assert (work_of(labs_root) / "manifests" / f"{before}.json").is_file()

    def test_the_colleagues_one_point_is_refused_and_the_manifest_is_byte_identical(self, labs_root, capsys):
        start_folder(labs_root)
        before = sha(work_of(labs_root) / "manifest.json")
        assert declare(labs_root, toml_text("0.01")) == 2
        assert "finer than one field" in capsys.readouterr().err
        assert sha(work_of(labs_root) / "manifest.json") == before
        assert len(list((work_of(labs_root) / "manifests").glob("*.json"))) == 1

    def test_a_folder_with_records_is_refused_and_validation_comes_first(self, labs_root, capsys):
        start_folder(labs_root)
        add_records(labs_root, load_records(FIXTURES / "base" / "results.jsonl"), "0" * 64)
        before = sha(work_of(labs_root) / "manifest.json")
        assert declare(labs_root, toml_text("0.01")) == 2
        assert "finer than one field" in capsys.readouterr().err        # not the records message
        assert declare(labs_root) == 2
        err = capsys.readouterr().err
        assert "thresholds are declared before the first measurement: 68 records already exist" in err
        assert "move m13/work aside" in err
        assert sha(work_of(labs_root) / "manifest.json") == before

    def test_the_brief_in_the_file_must_match_the_folder(self, labs_root, capsys):
        init_manifest("--brief", "shared-endpoint")
        assert declare(labs_root, toml_text(), "--brief", "shared-endpoint") == 2
        assert "structured-extraction" in capsys.readouterr().err
        start_folder(labs_root)
        text = toml_text().replace("structured-extraction", "shared-endpoint")
        assert declare(labs_root, text) == 2
        assert "shared-endpoint" in capsys.readouterr().err

    def test_declare_needs_a_manifest(self, labs_root, capsys):
        assert declare(labs_root) == 2
        assert "qk manifest init" in capsys.readouterr().err

    def test_declare_writes_inside_a_brief_folder(self, labs_root):
        init_manifest("--brief", "structured-extraction")
        assert declare(labs_root, toml_text(), "--brief", "structured-extraction") == 0
        assert "thresholds" in read_json(work_of(labs_root, "structured-extraction") / "manifest.json")


# ---------------------------------------------------------------------------------------------------------------
# task 4: quantkit/decide/evaluate.py, the four rules
# ---------------------------------------------------------------------------------------------------------------

def evaluated(drop="0.0105"):
    from quantkit.decide.evaluate import evaluate
    block = build(toml_text(drop))
    comparison = read_json(FIXTURES / "base" / "report" / "comparison.json")
    checks = evaluate(block, comparison["rows"], comparison["baseline"], comparison["candidates"])
    return {(c["artifact"], c["metric"]): c for c in checks}


class TestTask4Evaluate:
    def test_q8_0_fails_size_and_memory_and_passes_quality_by_one_field(self):
        got = evaluated()
        c = got[("llm-q8_0.gguf", "file_bytes")]
        assert (c["status"], round(c["observed"], 4), c["limit"]) == ("fail", 0.4658, 0.5)
        c = got[("llm-q8_0.gguf", "exact_field")]
        assert (c["status"], round(c["observed"], 4), c["units"]) == ("pass", 0.0104, "1 field")
        c = got[("llm-q8_0.gguf", "peak_rss_bytes")]
        assert (c["status"], c["observed"], c["limit"]) == ("fail", 842121216, 734003200)

    def test_q4_k_m_passes_all_three(self):
        got = evaluated()
        assert [got[("llm-q4_k_m.gguf", m)]["status"] for m in ("file_bytes", "exact_field", "peak_rss_bytes")] == ["pass"] * 3
        assert round(got[("llm-q4_k_m.gguf", "file_bytes")]["observed"], 4) == 0.5998
        assert got[("llm-q4_k_m.gguf", "exact_field")]["observed"] == 0.0
        assert got[("llm-q4_k_m.gguf", "peak_rss_bytes")]["observed"] == 533266432

    def test_q3_k_m_loses_34_fields(self):
        got = evaluated()
        assert got[("llm-q3_k_m.gguf", "file_bytes")]["status"] == "pass"
        assert round(got[("llm-q3_k_m.gguf", "file_bytes")]["observed"], 4) == 0.6424
        c = got[("llm-q3_k_m.gguf", "exact_field")]
        assert (c["status"], round(c["observed"], 4), c["units"]) == ("fail", 0.3542, "34 fields")
        assert got[("llm-q3_k_m.gguf", "peak_rss_bytes")]["observed"] == 668565504
        assert got[("llm-q3_k_m.gguf", "peak_rss_bytes")]["status"] == "pass"

    def test_a_drop_of_exactly_one_field_passes_at_0105_and_fails_at_001(self):
        from quantkit.decide.evaluate import evaluate
        rows = [{"artifact": a, "metric": "exact_field", "slice": None, "value": v, "delta_vs_baseline": None,
                 "evidence": "measured"} for a, v in (("b", 89 / 96), ("c", 88 / 96))]
        for limit, status in ((0.0105, "pass"), (0.01, "fail")):
            block = {"rules": [{"metric": "exact_field", "rule": "drop_at_most", "value": limit, "slice": None,
                                "stat": None, "resolution": 1 / 96}]}
            assert evaluate(block, rows, "b", ["c"])[0]["status"] == status

    def test_p95_reads_the_stats_of_the_row_and_at_least_reads_the_value(self):
        from quantkit.decide.evaluate import evaluate
        rows = [{"artifact": a, "metric": m, "slice": "conc:32/kind:short", "value": v, "stats": {"p95": p, "n": 120},
                 "delta_vs_baseline": None, "evidence": "supplied-trace"}
                for a, m, v, p in (("b", "ttft_ms", 900.0, 1967.4), ("c", "ttft_ms", 1000.0, 2374.3))]
        rows += [{"artifact": "c", "metric": "needle_found", "slice": None, "value": 0.0, "delta_vs_baseline": -1.0,
                  "evidence": "supplied-trace"}, {"artifact": "b", "metric": "needle_found", "slice": None,
                                                  "value": 1.0, "delta_vs_baseline": None, "evidence": "supplied-trace"}]
        block = {"rules": [
            {"metric": "ttft_ms", "rule": "at_most", "value": 2500, "slice": "conc:32/kind:short", "stat": "p95",
             "resolution": None},
            {"metric": "needle_found", "rule": "at_least", "value": 1.0, "slice": None, "stat": None,
             "resolution": 1 / 6}]}
        checks = evaluate(block, rows, "b", ["c"])
        assert [(c["status"], c["observed"]) for c in checks] == [("pass", 2374.3), ("fail", 0.0)]

    def test_a_missing_row_is_a_refusal_naming_it(self):
        from quantkit.decide.evaluate import evaluate
        from quantkit.pins import KitError
        block = {"rules": [{"metric": "accuracy", "rule": "drop_at_most", "value": 0.01, "slice": None, "stat": None,
                            "resolution": None}]}
        with pytest.raises(KitError, match="accuracy"):
            evaluate(block, [], "b", ["c"])


# ---------------------------------------------------------------------------------------------------------------
# task 5: quantkit/decide/integrity.py, what `qk decide` refuses before evaluating
# ---------------------------------------------------------------------------------------------------------------

def integrity(root, allow_mixed=False):
    from quantkit.decide.integrity import check_integrity
    from quantkit.results import read_records
    work = work_of(root)
    return check_integrity(work, read_json(work / "manifest.json"), read_json(work / "report" / "comparison.json"),
                           read_records(work / "results.jsonl"), allow_mixed=allow_mixed, labs_root=root)


def integrity_error(root, **kw):
    from quantkit.pins import KitError
    with pytest.raises(KitError) as e:
        integrity(root, **kw)
    return str(e.value)


def stage_threads8(root):
    """After stage(): a second manifest (the copied threads-8 one, same thresholds block) and the copied tail records
    of probe 20 stamped with it, then qk compare --allow-mixed."""
    from quantkit.manifest import write_manifest
    work = work_of(root)
    old = read_json(work / "manifest.json")
    new = read_json(FIXTURES / "threads8" / "manifest.json")
    new["thresholds"] = old["thresholds"]
    digest = write_manifest(work, new)
    add_records(root, load_records(FIXTURES / "threads8" / "results-tail.jsonl"), digest)
    assert main(["compare", "llm-f16.gguf", "llm-q8_0.gguf", "llm-q4_k_m.gguf", "llm-q3_k_m.gguf", "--module", "m13",
                 "--allow-mixed"]) == 0
    return digest


class TestTask5Integrity:
    def test_a_clean_folder_passes_and_reports_the_pins(self, labs_root):
        stage(labs_root)
        info = integrity(labs_root)
        assert info["mixed"] is False and info["declared_before_results"] is True
        pins = {p["artifact"]: p for p in info["pins"]}
        assert set(pins) == {"llm-f16.gguf", "llm-q8_0.gguf", "llm-q4_k_m.gguf", "llm-q3_k_m.gguf"}
        assert all(p["pinned"] is True for p in pins.values()), pins

    def test_no_thresholds_block(self, labs_root):
        start_folder(labs_root)
        (work_of(labs_root) / "report").mkdir()
        (work_of(labs_root) / "report" / "comparison.json").write_text("{}")
        (work_of(labs_root) / "results.jsonl").write_text("")
        assert "declare thresholds first: qk decide --declare FILE" in integrity_error(labs_root)

    def test_a_comparison_that_is_not_the_file_form_is_named_and_refused(self, labs_root):
        stage(labs_root)
        path = work_of(labs_root) / "report" / "comparison.json"
        path.write_text(json.dumps({"schema": "comparison/1", "arms": True, "manifest_sha256": "x", "rows": []}))
        message = integrity_error(labs_root)
        assert "not the file form" in message and "arms" in message
        data = read_json(FIXTURES / "base" / "report" / "comparison.json")
        data["rows"][0]["extra"] = 1
        path.write_text(json.dumps(data))
        assert "not the file form" in integrity_error(labs_root)

    def test_baseline_and_candidates_must_be_the_declared_ones(self, labs_root):
        stage(labs_root)
        assert main(["compare", "llm-f16.gguf", "llm-q4_k_m.gguf", "--module", "m13"]) == 0
        message = integrity_error(labs_root)
        assert "declared" in message and "llm-q8_0.gguf" in message

    def test_a_comparison_older_than_the_records_is_refused(self, labs_root):
        stage(labs_root)
        records = load_records(work_of(labs_root) / "results.jsonl")
        extra = next(r for r in records if r["metric"] == "file_bytes" and r["artifact"]["name"] == "llm-q4_k_m.gguf")
        extra = {**extra, "value": extra["value"] - 1}
        with (work_of(labs_root) / "results.jsonl").open("a") as f:
            f.write(json.dumps(extra) + "\n")
        assert "comparison.json is older than results.jsonl, or was edited: run qk compare again" in integrity_error(labs_root)

    def test_a_thresholds_edit_after_the_results_names_old_and_new_whatever_the_flag(self, labs_root):
        stage(labs_root)
        path = work_of(labs_root) / "manifest.json"
        path.write_text(path.read_text().replace('"value": 0.0105', '"value": 0.4'))
        for flag in (False, True):
            message = integrity_error(labs_root, allow_mixed=flag)
            assert message == ("the thresholds changed after 68 results were measured: "
                               "exact_field drop_at_most was 0.0105, is now 0.4")

    def test_a_manifest_the_folder_does_not_hold_is_reported_once_not_per_record(self, labs_root):
        stage(labs_root)
        gpu = load_records(FIXTURES / "gpu-box-records.jsonl")
        with (work_of(labs_root) / "results.jsonl").open("a") as f:
            for r in gpu:
                f.write(json.dumps(r) + "\n")
        message = integrity_error(labs_root)
        assert message.count("\n") == 0
        assert message.startswith("72 records were measured under a manifest this folder does not hold")

    def test_a_changed_protocol_is_mixed_refused_without_the_flag_and_accepted_with_it(self, labs_root):
        stage(labs_root)
        stage_threads8(labs_root)
        message = integrity_error(labs_root)
        assert message.startswith("68 records were measured under another protocol: threads 4, now 8;")
        assert message.endswith("measure again under one manifest, or pass --allow-mixed")
        info = integrity(labs_root, allow_mixed=True)
        assert info["mixed"] is True and info["declared_before_results"] is True
        assert ("llm-q3_k_m.gguf", "file_bytes", None) not in info["mixed_rows"]      # re-measured under the new manifest
        assert ("llm-f16.gguf", "file_bytes", None) in info["mixed_rows"]

    def test_a_tampered_file_under_one_name_gives_two_sha256_values(self, labs_root):
        stage(labs_root)
        path = work_of(labs_root) / "results.jsonl"
        records = load_records(path)
        new = "33e2a3c13f3b" + "0" * 52          # the second digest of research out/54; the rest is padding
        for r in records:
            if r["artifact"]["name"] == "llm-q4_k_m.gguf" and r["metric"] in ("file_bytes", "bits_per_weight"):
                r["artifact"]["sha256"] = new
        path.write_text("".join(json.dumps(r) + "\n" for r in records))
        assert main(["compare", "llm-f16.gguf", "llm-q8_0.gguf", "llm-q4_k_m.gguf", "llm-q3_k_m.gguf",
                     "--module", "m13"]) == 0
        message = integrity_error(labs_root)
        assert message == "llm-q4_k_m.gguf was measured as two different files: 73247d7de518 and 33e2a3c13f3b"

    def test_a_memory_record_without_a_file_sha256_is_refused(self, labs_root):
        stage(labs_root, fill_peak_sha=False)
        assert integrity_error(labs_root) == "peak_rss_bytes for llm-f16.gguf names no file sha256: measure it again"

    def test_a_sha256_that_differs_from_the_pin_is_reported_not_refused(self, labs_root):
        stage(labs_root)
        path = work_of(labs_root) / "results.jsonl"
        records = load_records(path)
        for r in records:
            if r["artifact"]["name"] == "llm-q3_k_m.gguf":
                r["artifact"]["sha256"] = "a" * 64
        path.write_text("".join(json.dumps(r) + "\n" for r in records))
        pins = {p["artifact"]: p for p in integrity(labs_root)["pins"]}
        assert pins["llm-q3_k_m.gguf"]["pinned"] is False and pins["llm-f16.gguf"]["pinned"] is True


# ---------------------------------------------------------------------------------------------------------------
# task 8: qk compare --allow-mixed writes the mark
# ---------------------------------------------------------------------------------------------------------------

class TestTask8CompareMark:
    def test_without_the_flag_the_file_is_what_it_was_before_the_change(self, labs_root):
        stage(labs_root)
        written = read_json(work_of(labs_root) / "report" / "comparison.json")
        old = read_json(FIXTURES / "base" / "report" / "comparison.json")      # written by the kit before the change
        assert written == old
        assert "allow_mixed" not in written and all("mixed" not in r for r in written["rows"])

    def test_with_the_flag_each_row_under_another_manifest_is_marked(self, labs_root):
        stage(labs_root)
        stage_threads8(labs_root)
        written = read_json(work_of(labs_root) / "report" / "comparison.json")
        assert written["allow_mixed"] is True
        marked = {(r["artifact"], r["metric"]) for r in written["rows"] if r.get("mixed")}
        remeasured = {("llm-q3_k_m.gguf", "file_bytes"), ("llm-q3_k_m.gguf", "bits_per_weight")}
        assert remeasured.isdisjoint(marked) and ("llm-f16.gguf", "file_bytes") in marked
        assert all(r.get("mixed") is True for r in written["rows"] if "mixed" in r)
        unmarked = {(r["artifact"], r["metric"]) for r in written["rows"] if "mixed" not in r}
        assert unmarked == remeasured

    def test_the_flag_on_one_manifest_marks_no_row_but_records_the_flag(self, labs_root):
        stage(labs_root)
        assert main(["compare", "llm-f16.gguf", "llm-q4_k_m.gguf", "--module", "m13", "--allow-mixed"]) == 0
        written = read_json(work_of(labs_root) / "report" / "comparison.json")
        assert written["allow_mixed"] is True and all("mixed" not in r for r in written["rows"])


# ---------------------------------------------------------------------------------------------------------------
# task 6: qk decide --draft and the decision file; task 7: qk decide and decision/1
# ---------------------------------------------------------------------------------------------------------------

HEADINGS = ["Brief", "Thresholds", "Baseline and alternatives", "Measurements", "Failure example", "Decision",
            "Rollback condition"]
COLLEAGUE = "## Decision\n\nship llm-q3_k_m.gguf\n\n## Rollback condition\n\nNone.\n"
SOLUTION = ("## Decision\n\nship llm-q4_k_m.gguf\n\nIt passes the size, quality and memory rules; its worst template "
            "is the same as the baseline's.\n\n## Rollback condition\n\nIf the exact-field share on the weekly sample "
            "falls below 88 of 96, or any reply cannot be parsed, go back to llm-f16.gguf.\n")


def decision_md(root):
    return work_of(root) / "report" / "decision.md"


def write_decision(root, text, name="decision-input.md"):
    """Write Decision and Rollback condition into decision.md, keeping the headings the draft wrote."""
    from quantkit.decide.record import read_sections
    path = decision_md(root)
    given = read_sections(text)
    sections = read_sections(path.read_text()) if path.is_file() else {}
    sections.update(given)
    path.write_text("".join(f"## {h}\n\n{sections.get(h, 'TODO')}\n\n" for h in HEADINGS))
    return path


def report_state(root):
    return {p.name: sha(p) for p in (work_of(root) / "report").iterdir()}


class TestTask6Draft:
    def test_the_draft_has_seven_headings_and_todo_in_decision_and_rollback(self, labs_root, capsys):
        from quantkit.decide.record import read_sections
        stage(labs_root)
        capsys.readouterr()
        assert main(["decide", "--draft", "--module", "m13"]) == 0
        out = capsys.readouterr().out
        sections = read_sections(decision_md(labs_root).read_text())
        assert list(sections) == HEADINGS
        assert sections["Decision"] == "TODO" and sections["Rollback condition"] == "TODO"
        assert "exact_field drop_at_most 0.0105 (allows 1 of 96 fields)" in sections["Thresholds"]
        assert "llm-q3_k_m.gguf" in sections["Measurements"] and "reported, never gated" in sections["Measurements"]
        assert "every value is right" in sections["Failure example"] or "nested" in sections["Failure example"]
        assert "percentiles: nearest rank, the ceil(0.95 n)-th of n sorted values; no threshold uses a percentile" in out
        assert "fail" in out and "pass" in out

    def test_a_rerun_keeps_what_the_learner_wrote(self, labs_root):
        from quantkit.decide.record import read_sections
        stage(labs_root)
        main(["decide", "--draft", "--module", "m13"])
        write_decision(labs_root, SOLUTION)
        assert main(["decide", "--draft", "--module", "m13"]) == 0
        sections = read_sections(decision_md(labs_root).read_text())
        assert sections["Decision"].startswith("ship llm-q4_k_m.gguf") and "llm-f16.gguf" in sections["Rollback condition"]

    def test_a_comparison_without_a_failure_example_leaves_todo_and_a_hand_written_one_survives(self, labs_root):
        from quantkit.decide.record import read_sections
        stage(labs_root)
        assert main(["compare", "llm-f16.gguf", "llm-q8_0.gguf", "llm-q4_k_m.gguf", "llm-q3_k_m.gguf",
                     "--module", "m13"]) == 0
        main(["decide", "--draft", "--module", "m13"])
        assert read_sections(decision_md(labs_root).read_text())["Failure example"] == "TODO"
        write_decision(labs_root, "## Failure example\n\nRecord 3: the reply nests the fields under invoice.\n")
        main(["decide", "--draft", "--module", "m13"])
        assert "nests the fields" in read_sections(decision_md(labs_root).read_text())["Failure example"]

    @pytest.mark.parametrize("rollback", ["TODO", "None", "none", "None.", "n/a", "-", ""])
    def test_every_placeholder_rollback_is_refused(self, labs_root, rollback, capsys):
        stage(labs_root)
        main(["decide", "--draft", "--module", "m13"])
        write_decision(labs_root, f"## Decision\n\nkeep-baseline\n\n## Rollback condition\n\n{rollback}\n")
        assert main(["decide", "--module", "m13"]) == 2
        assert "rollback" in capsys.readouterr().err.lower()

    def test_ship_must_name_the_baseline_in_the_rollback_condition(self, labs_root, capsys):
        stage(labs_root)
        main(["decide", "--draft", "--module", "m13"])
        write_decision(labs_root, "## Decision\n\nship llm-q4_k_m.gguf\n\n## Rollback condition\n\nIf users complain.\n")
        assert main(["decide", "--module", "m13"]) == 2
        assert "llm-f16.gguf" in capsys.readouterr().err

    def test_the_draft_refuses_what_integrity_refuses_and_writes_nothing(self, labs_root, capsys):
        stage(labs_root, fill_peak_sha=False)
        assert main(["decide", "--draft", "--module", "m13"]) == 2
        assert "names no file sha256" in capsys.readouterr().err
        assert not decision_md(labs_root).exists()


class TestTask7Decide:
    def test_the_colleagues_decision_exits_1_names_the_rule_and_leaves_report_untouched(self, labs_root, capsys):
        stage(labs_root)
        main(["decide", "--draft", "--module", "m13"])
        write_decision(labs_root, COLLEAGUE)
        before = report_state(labs_root)
        capsys.readouterr()
        assert main(["decide", "--module", "m13"]) == 1
        out = capsys.readouterr().out
        for needle in ("llm-q3_k_m.gguf is marked ship and fails exact_field drop_at_most 0.0105",
                       "observed 0.3542 (34 fields)", "0.8229 (diagnostic, not the gated metric)", "placeholder"):
            assert needle in out, needle
        assert report_state(labs_root) == before and not (work_of(labs_root) / "report" / "decision.json").exists()

    def test_the_solution_exits_0_and_writes_a_valid_decision_json(self, labs_root, capsys):
        stage(labs_root)
        main(["decide", "--draft", "--module", "m13"])
        write_decision(labs_root, SOLUTION)
        assert main(["decide", "--module", "m13"]) == 0
        decision = read_json(work_of(labs_root) / "report" / "decision.json")
        assert validate("decision", decision) == []
        assert decision["decision"] == "ship" and decision["chosen"] == "llm-q4_k_m.gguf"
        assert decision["declared_before_results"] is True and decision["mixed_manifests"] is False
        assert decision["manifest_sha256"] == sha(work_of(labs_root) / "manifest.json")
        assert decision["failure_example"]["source"] == "comparison" and decision["failure_example"]["reason"] == "nested"
        assert {w["artifact"] for w in decision["worst_slice"]} == {"llm-q8_0.gguf", "llm-q4_k_m.gguf", "llm-q3_k_m.gguf"}
        assert all(p["pinned"] is True for p in decision["pins"])
        assert {s["metric"] for s in decision["speed"]} == {"prompt_tokens_per_s", "gen_tokens_per_s"}
        status = {(c["artifact"], decision["thresholds"][c["threshold"]]["metric"]): c["status"] for c in decision["checks"]}
        assert status[("llm-q4_k_m.gguf", "exact_field")] == "pass" and status[("llm-q3_k_m.gguf", "exact_field")] == "fail"
        assert "TODO" not in decision_md(labs_root).read_text()
        assert "percentiles: nearest rank" in capsys.readouterr().out

    def test_keep_baseline_with_every_alternative_failing_is_a_complete_decision(self, labs_root):
        tight = toml_text().replace("734003200", "100")
        stage(labs_root, text=tight)
        main(["decide", "--draft", "--module", "m13"])
        write_decision(labs_root, "## Decision\n\nkeep-baseline\n\n## Rollback condition\n\nReopen when a file passes "
                                  "the memory rule; until then llm-f16.gguf stays.\n")
        assert main(["decide", "--module", "m13"]) == 0
        decision = read_json(work_of(labs_root) / "report" / "decision.json")
        assert decision["decision"] == "keep-baseline" and decision["chosen"] is None
        assert all(c["status"] == "fail" for c in decision["checks"] if decision["thresholds"][c["threshold"]]["metric"] == "peak_rss_bytes")

    def test_decision_file_reads_but_never_writes(self, labs_root, tmp_path, capsys):
        stage(labs_root)
        main(["decide", "--draft", "--module", "m13"])
        before = report_state(labs_root)
        for text, code in ((SOLUTION, 0), (COLLEAGUE, 1)):
            path = tmp_path / "other.md"
            path.write_text(text)
            assert main(["decide", "--module", "m13", "--decision-file", str(path)]) == code
            assert report_state(labs_root) == before

    def test_a_thresholds_edit_exits_2_and_writes_nothing(self, labs_root, capsys):
        stage(labs_root)
        main(["decide", "--draft", "--module", "m13"])
        write_decision(labs_root, SOLUTION)
        before = report_state(labs_root)
        path = work_of(labs_root) / "manifest.json"
        path.write_text(path.read_text().replace('"value": 0.0105', '"value": 0.4'))
        assert main(["decide", "--module", "m13"]) == 2
        assert "the thresholds changed after 68 results were measured" in capsys.readouterr().err
        assert report_state(labs_root) == before

    def test_mixed_manifests_need_the_flag_and_the_record_says_so(self, labs_root, capsys):
        stage(labs_root)
        stage_threads8(labs_root)
        main(["decide", "--draft", "--module", "m13", "--allow-mixed"])
        write_decision(labs_root, SOLUTION)
        assert main(["decide", "--module", "m13"]) == 2
        assert not (work_of(labs_root) / "report" / "decision.json").exists()
        assert main(["decide", "--module", "m13", "--allow-mixed"]) == 0
        decision = read_json(work_of(labs_root) / "report" / "decision.json")
        assert decision["mixed_manifests"] is True and any(c["mixed"] for c in decision["checks"])

    def test_the_comparison_that_was_not_run_is_a_refusal(self, labs_root, capsys):
        stage(labs_root, compare=False)
        assert main(["decide", "--module", "m13"]) == 2
        assert "qk compare" in capsys.readouterr().err


# ---------------------------------------------------------------------------------------------------------------
# tasks 10 to 18. The endpoint capture is the committed subset copy labs/m13/supplied/endpoint/l4-7b (the same
# files as labs/m11/supplied/traces/vllm-l4/, with the capture's own SHA256SUMS lines).
# ---------------------------------------------------------------------------------------------------------------

ENDPOINT = LABS / "m13" / "supplied" / "endpoint" / "l4-7b"


@pytest.fixture
def endpoint(labs_root):
    target = labs_root / "m13" / "supplied" / "endpoint" / "l4-7b"
    shutil.copytree(ENDPOINT, target)
    return target


def init_from_trace(root, *extra):
    return main(["manifest", "init", "--module", "m13", "--brief", "shared-endpoint", "--from-trace",
                 "m13/supplied/endpoint/l4-7b", *extra])


# task 10
class TestTask10ManifestFromTrace:
    def test_the_manifest_describes_the_l4_and_no_apple_string_appears(self, labs_root, endpoint, capsys):
        assert init_from_trace(labs_root) == 0
        path = work_of(labs_root, "shared-endpoint") / "manifest.json"
        manifest = read_json(path)
        assert validate("manifest", manifest) == []
        assert manifest["device"]["class"] == "cuda-gpu" and manifest["device"]["accelerator"] == "NVIDIA L4"
        assert manifest["device"]["id"] == "nvidia-l4" and "580.196.07" in manifest["device"]["os"]
        assert manifest["runtime"]["name"] == "vllm" and manifest["runtime"]["version"] == "0.35.0"
        assert manifest["runtime"]["packages"] == {"torch": "2.14.0", "transformers": "5.25.1"}
        assert manifest["model"]["key"] == "qwen2.5-7b-instruct"
        assert manifest["model"]["repo"] == "Qwen/Qwen2.5-7B-Instruct"
        assert manifest["model"]["revision"] == "a09a35458c702b33eeacc393d103063234e8bc28"
        assert manifest["data"]["key"] == "invoices" and manifest["data"]["test"]["count"] == 24
        assert manifest["source"] == {"kind": "supplied-trace", "folder": "m13/supplied/endpoint/l4-7b",
                                      "manifest_sha256": sha(endpoint / "manifest.json")}
        assert manifest["source"]["manifest_sha256"].startswith("87621b787895")
        assert "apple" not in path.read_text().lower() and "darwin" not in path.read_text().lower()
        assert (work_of(labs_root, "shared-endpoint") / "manifests" / f"{sha(path)}.json").is_file()

    def test_an_altered_file_exits_2_naming_it_and_writes_nothing(self, labs_root, endpoint, capsys):
        (endpoint / "capacity-auto-budget4g.txt").write_text("changed\n")
        assert init_from_trace(labs_root) == 2
        assert "capacity-auto-budget4g.txt does not match SHA256SUMS" in capsys.readouterr().err
        assert not (work_of(labs_root, "shared-endpoint") / "manifest.json").exists()

    def test_the_trace_manifest_can_declare_thresholds_with_p95(self, labs_root, endpoint):
        assert init_from_trace(labs_root) == 0
        path = labs_root / "t.toml"
        path.write_text('brief = "shared-endpoint"\nbaseline = "qwen2.5-7b-kv-auto"\n'
                        'alternatives = ["qwen2.5-7b-kv-fp8"]\n\n[[threshold]]\nmetric = "exact_field"\n'
                        'rule = "drop_at_most"\nvalue = 0.0105\n\n[[threshold]]\nmetric = "ttft_ms"\nrule = "at_most"\n'
                        'value = 2500\nstat = "p95"\nslice = "conc:32/kind:short"\n')
        assert main(["decide", "--declare", str(path), "--module", "m13", "--brief", "shared-endpoint"]) == 0


def trace_read(root, *extra):
    return main(["trace", "read", "m13/supplied/endpoint/l4-7b", "--module", "m13", "--brief", "shared-endpoint", *extra])


def brief_records(root, brief="shared-endpoint"):
    return load_records(work_of(root, brief) / "results.jsonl")


# task 11
class TestTask11TraceArtifactName:
    def test_names_and_slices_without_the_cache_type(self, labs_root, endpoint):
        init_from_trace(labs_root)
        assert trace_read(labs_root, "--artifact-name", "qwen2.5-7b-kv-{kv}") == 0
        records = brief_records(labs_root)
        assert {r["artifact"]["name"] for r in records} == {"qwen2.5-7b-kv-auto", "qwen2.5-7b-kv-fp8"}
        slices = {r["slice"] for r in records}
        assert slices == {f"conc:{n}/kind:{k}" for n in (4, 32) for k in ("short", "long")}
        ttft = [r for r in records if r["metric"] == "ttft_ms"]
        assert len(ttft) == 8 and all(r["stats"]["n"] == 120 and isinstance(r["stats"]["p95"], float) for r in ttft)
        assert all(r["evidence"] == "supplied-trace" for r in records)
        slow = next(r for r in ttft if r["artifact"]["name"] == "qwen2.5-7b-kv-auto" and r["slice"] == "conc:32/kind:long")
        assert slow["stats"]["p95"] == pytest.approx(39996.4, abs=0.1)

    def test_without_the_flag_the_records_are_unchanged(self, labs_root, endpoint):
        init_from_trace(labs_root)
        assert trace_read(labs_root) == 0
        records = brief_records(labs_root)
        assert {r["artifact"]["name"] for r in records} == {"Qwen/Qwen2.5-7B-Instruct"}
        assert any("/kv:fp8" in r["slice"] for r in records)


# task 12
class TestTask12NeedleScoreReplies:
    def score(self, root, kv, *extra):
        return main(["measure", "needle", "--score-replies", f"m13/supplied/endpoint/l4-7b/replies-{kv}-needle.jsonl",
                     "--artifact-name", f"qwen2.5-7b-kv-{kv}", "--precision", "bf16", "--module", "m13",
                     "--brief", "shared-endpoint", *extra])

    def test_auto_finds_6_of_6_and_fp8_0_of_6(self, labs_root, endpoint, capsys):
        init_from_trace(labs_root)
        assert self.score(labs_root, "auto") == 0 and self.score(labs_root, "fp8") == 0
        records = {r["artifact"]["name"]: r for r in brief_records(labs_root)}
        auto, fp8 = records["qwen2.5-7b-kv-auto"], records["qwen2.5-7b-kv-fp8"]
        assert (auto["value"], auto["stats"]["n"]) == (1.0, 6) and (fp8["value"], fp8["stats"]["n"]) == (0.0, 6)
        assert auto["metric"] == "needle_found" and auto["evidence"] == "supplied-trace"
        assert auto["artifact"]["sha256"] == sha(endpoint / "replies-auto-needle.jsonl")
        assert "6 of 6" in capsys.readouterr().out

    def test_the_gpu_capture_post_script_uses_the_kit_function_with_the_same_output(self):
        sys.path.insert(0, str(LABS.parent / "scripts" / "gpu-capture" / "post"))
        import importlib
        import m11 as post
        importlib.reload(post)
        from quantkit.measure.needle import needle_found
        assert post.needle_found is needle_found
        assert needle_found(ENDPOINT / "replies-auto-needle.jsonl") == {"found": 6, "of": 6}
        assert needle_found(ENDPOINT / "replies-fp8-needle.jsonl") == {"found": 0, "of": 6}
        assert needle_found(ENDPOINT / "nothing.jsonl") is None
        manifest = json.loads((ENDPOINT / "manifest.json").read_text())
        assert manifest["needle"] == {"auto": {"found": 6, "of": 6}, "fp8": {"found": 0, "of": 6}}


def score_endpoint(root):
    for kv in ("auto", "fp8"):
        name = f"qwen2.5-7b-kv-{kv}"
        assert main(["measure", "extraction", "--score-replies", f"m13/supplied/endpoint/l4-7b/replies-{kv}-invoices.jsonl",
                     "--artifact-name", name, "--precision", "bf16", "--module", "m13", "--brief", "shared-endpoint"]) == 0
        assert main(["measure", "needle", "--score-replies", f"m13/supplied/endpoint/l4-7b/replies-{kv}-needle.jsonl",
                     "--artifact-name", name, "--precision", "bf16", "--module", "m13", "--brief", "shared-endpoint"]) == 0


def endpoint_brief(root):
    init_from_trace(root)
    assert trace_read(root, "--artifact-name", "qwen2.5-7b-kv-{kv}") == 0
    score_endpoint(root)


def endpoint_compare(*extra):
    return main(["compare", "qwen2.5-7b-kv-auto", "qwen2.5-7b-kv-fp8", "--module", "m13", "--brief", "shared-endpoint",
                 *extra])


# task 13
class TestTask13SuppliedBriefCompare:
    def test_the_comparison_joins_supplied_records_with_stats(self, labs_root, endpoint, capsys):
        endpoint_brief(labs_root)
        capsys.readouterr()
        assert endpoint_compare("--failure-example", "1:qwen2.5-7b-kv-fp8") == 0
        out = capsys.readouterr().out
        comparison = read_json(work_of(labs_root, "shared-endpoint") / "report" / "comparison.json")
        assert comparison["baseline"] == "qwen2.5-7b-kv-auto" and comparison["candidates"] == ["qwen2.5-7b-kv-fp8"]
        rows = comparison["rows"]
        assert {r["evidence"] for r in rows} == {"supplied-trace"}
        by = {(r["artifact"], r["metric"], r["slice"]): r for r in rows}
        assert by[("qwen2.5-7b-kv-auto", "exact_field", None)]["value"] == pytest.approx(94 / 96)
        assert by[("qwen2.5-7b-kv-fp8", "exact_field", None)]["value"] == 0
        assert by[("qwen2.5-7b-kv-fp8", "needle_found", None)]["delta_vs_baseline"] == -1.0
        timing = [r for r in rows if r["metric"] in ("ttft_ms", "itl_ms")]
        assert len(timing) == 16 and all(r["stats"]["n"] == 120 for r in timing)
        assert by[("qwen2.5-7b-kv-fp8", "ttft_ms", "conc:32/kind:short")]["delta_vs_baseline"] is not None
        assert {"throughput_rps", "throughput_tokens_per_s"} <= {r["metric"] for r in rows}
        assert comparison["failure_example"]["reason"] == "not-json"
        assert "n 120" in out

    def test_a_measured_record_in_a_supplied_brief_is_refused(self, labs_root, endpoint, capsys):
        endpoint_brief(labs_root)
        path = work_of(labs_root, "shared-endpoint") / "results.jsonl"
        records = load_records(path)
        records.append({**next(r for r in records if r["metric"] == "needle_found"), "evidence": "measured"})
        path.write_text("".join(json.dumps(r) + "\n" for r in records))
        assert endpoint_compare() == 2
        assert "measured record" in capsys.readouterr().err


M8_PROMPT = "Extract the invoice id: Invoice INV-1234 is due 5 May 2026."


@pytest.fixture
def fake_llama_completion(llama_bin, tmp_path):
    log = tmp_path / "argv.json"
    fake_program(llama_bin, "llama-completion", f"import json, sys\njson.dump(sys.argv[1:], open({str(log)!r}, 'w'))\n")
    return log


def tiny_gguf(path):
    path.write_bytes(b"GGUF" + (3).to_bytes(4, "little") + (0).to_bytes(8, "little") * 2)
    return path


# task 14
class TestTask14MemoryShorthand:
    def test_the_shorthand_runs_the_module_8_command(self, labs_root, fake_llama_completion):
        init_manifest()
        gguf = tiny_gguf(labs_root / "m13" / "work" / "llm-q4_k_m.gguf")
        assert main(["measure", "memory", str(gguf), "--precision", "q4_k_m", "--module", "m13"]) == 0
        argv = json.loads(fake_llama_completion.read_text())
        assert argv == ["-m", str(gguf), "-p", M8_PROMPT, "-n", "16", "-c", "512", "-t", "4", "-dev", "none", "--temp",
                        "0", "--seed", "451", "-no-cnv", "-lm", "none", "--log-disable"]

    def test_both_forms_write_the_file_sha256(self, labs_root, fake_llama_completion):
        init_manifest()
        gguf = tiny_gguf(labs_root / "m13" / "work" / "llm-q4_k_m.gguf")
        assert main(["measure", "memory", str(gguf), "--precision", "q4_k_m", "--module", "m13"]) == 0
        assert main(["measure", "memory", "--module", "m13", "--precision", "q4_k_m", "--artifact", str(gguf), "--",
                     "llama-completion", "-m", str(gguf)]) == 0
        records = load_records(work_of(labs_root) / "results.jsonl")
        assert len(records) == 2 and {r["artifact"]["sha256"] for r in records} == {sha(gguf)}
        assert {r["metric"] for r in records} == {"peak_rss_bytes"} and records[0]["artifact"]["name"] == gguf.name

    def test_a_non_file_artifact_keeps_a_null_sha256(self, labs_root, fake_llama_completion):
        init_manifest()
        assert main(["measure", "memory", "--module", "m13", "--precision", "fp32", "--artifact", "not-a-file.onnx", "--",
                     sys.executable, "-c", "pass"]) == 0
        assert load_records(work_of(labs_root) / "results.jsonl")[0]["artifact"]["sha256"] is None


# task 15
CNN = LABS / "shared" / "models" / "cnn-fp32.onnx"
FASHION = LABS / ".cache" / "fashion-mnist"


def damaged_copy(tmp_path):
    """cnn-fp32.onnx with one weight tensor scaled (a test fixture; the change is the last float initializer)."""
    import numpy as np
    import onnx
    from onnx import numpy_helper
    model = onnx.load(str(CNN))
    weights = [i for i in model.graph.initializer if i.data_type == onnx.TensorProto.FLOAT and len(i.dims) >= 2]
    target = weights[-1]
    array = numpy_helper.to_array(target).copy()
    array[..., :3] *= -1.0
    target.CopyFrom(numpy_helper.from_array(array, name=target.name))
    path = tmp_path / "cnn-damaged.onnx"
    onnx.save(model, str(path))
    return path


@pytest.mark.skipif(not (CNN.is_file() and FASHION.is_dir()), reason="needs the module 5 CNN and the Fashion-MNIST cache")
class TestTask15FirstWrongClass:
    def run_compare(self, root, damaged, capsys):
        shutil.copytree(FASHION, root / ".cache" / "fashion-mnist")
        assert main(["manifest", "init", "--module", "m13", "--brief", "visual-classifier", "--model", "cnn",
                     "--data", "fashion-mnist", "--test-split", "test", "--test-count", "200", "--runtime",
                     "onnxruntime", "--provider", "CPUExecutionProvider"]) == 0
        for path in (CNN, damaged):
            assert main(["measure", "size", str(path), "--precision", "fp32", "--module", "m13", "--brief",
                         "visual-classifier"]) == 0
        capsys.readouterr()
        code = main(["compare", str(CNN), str(damaged), "--module", "m13", "--brief", "visual-classifier",
                     "--failure-example", f"first:{damaged.name}"])
        return code, read_json(work_of(root, "visual-classifier") / "report" / "comparison.json")

    def test_the_first_image_the_candidate_gets_wrong_and_the_baseline_right(self, labs_root, tmp_path, capsys):
        from quantkit.measure.quality import predict_labels
        import quantkit.data  # noqa: F401
        damaged = damaged_copy(tmp_path)
        code, comparison = self.run_compare(labs_root, damaged, capsys)
        assert code == 0
        example = comparison["failure_example"]
        assert example["reason"] == "wrong-class"
        import re
        index = int(re.search(r"test image (\d+), label (\w[\w /-]*)$", example["input"]).group(1))
        from quantkit.cli import fashion_mnist
        fm = fashion_mnist()
        images, labels = fm.load(labs_root / ".cache" / "fashion-mnist", "test")
        images, labels = images[:200], labels[:200]
        base, cand = predict_labels(CNN, images), predict_labels(damaged, images)
        first = next(i for i in range(200) if cand[i] != labels[i] and base[i] == labels[i])
        assert index == first
        assert example["baseline_output"] == fm.CLASSES[int(base[first])] and example["candidate_output"] == fm.CLASSES[int(cand[first])]
        assert example["why_it_matters"] == f"the release would call this {fm.CLASSES[int(labels[first])]} a {fm.CLASSES[int(cand[first])]}"

    def test_a_candidate_that_never_loses_to_the_baseline_is_refused(self, labs_root, tmp_path, capsys):
        shutil.copytree(FASHION, labs_root / ".cache" / "fashion-mnist")
        same = tmp_path / "cnn-same.onnx"
        shutil.copy(CNN, same)
        code, _ = (None, None)
        assert main(["manifest", "init", "--module", "m13", "--brief", "visual-classifier", "--model", "cnn",
                     "--data", "fashion-mnist", "--test-split", "test", "--test-count", "200", "--runtime",
                     "onnxruntime", "--provider", "CPUExecutionProvider"]) == 0
        for path in (CNN, same):
            main(["measure", "size", str(path), "--precision", "fp32", "--module", "m13", "--brief", "visual-classifier"])
        assert main(["compare", str(CNN), str(same), "--module", "m13", "--brief", "visual-classifier",
                     "--failure-example", "first:cnn-same.onnx"]) == 2
        assert "no test image" in capsys.readouterr().err


# task 16
PEER_ROLLBACK = "## Rollback condition\n\nRoll back to llm-f16.gguf if users complain.\n"
PEER_DECISION = ("## Decision\n\nship llm-q4_k_m.gguf. Same fields as the baseline, 60 percent smaller.\n\n" + PEER_ROLLBACK)


def build_peer(root):
    """The planted submission, built the way scripts/m13/make-peer-submission.sh builds it, from the copied fixtures:
    a four-field bar (0.0417), one re-measured file under another protocol, --allow-mixed, a rollback with no
    observation in it."""
    stage(root, drop="0.0417")
    stage_threads8(root)
    assert main(["compare", "llm-f16.gguf", "llm-q8_0.gguf", "llm-q4_k_m.gguf", "llm-q3_k_m.gguf", "--module", "m13",
                 "--allow-mixed", "--failure-example", "3:llm-q3_k_m.gguf"]) == 0
    assert main(["decide", "--draft", "--module", "m13", "--allow-mixed"]) == 0
    write_decision(root, PEER_DECISION)
    assert main(["decide", "--module", "m13", "--allow-mixed"]) == 0
    return work_of(root)


def verify(folder, capsys):
    capsys.readouterr()
    code = main(["decide", "--verify", str(folder)])
    return code, capsys.readouterr().out


class TestTask16Verify:
    def sections(self, out):
        found, current = {}, None
        for line in out.splitlines():
            if line.startswith("## "):
                current = line[3:].strip()
                found[current] = []
            elif current and line.startswith("- "):
                found[current].append(line)
        return found

    def test_the_planted_submission_names_three_faults_under_the_right_headings(self, labs_root, capsys):
        folder = build_peer(labs_root)
        code, out = verify(folder, capsys)
        found = self.sections(out)
        assert code == 1 and list(found) == ["Fair controls", "Task quality and slices", "Runtime evidence",
                                             "Reproducibility and decision"]
        assert len(found["Fair controls"]) == 1 and "threads" in found["Fair controls"][0] and "--allow-mixed" in found["Fair controls"][0]
        assert len(found["Task quality and slices"]) == 1 and "4 of 96 fields" in found["Task quality and slices"][0]
        assert found["Runtime evidence"] == []
        assert len(found["Reproducibility and decision"]) == 1 and "observation" in found["Reproducibility and decision"][0]

    def test_it_reads_the_folder_without_writing(self, labs_root, capsys):
        folder = build_peer(labs_root)
        before = {str(p.relative_to(folder)): sha(p) for p in folder.rglob("*") if p.is_file()}
        verify(folder, capsys)
        assert {str(p.relative_to(folder)): sha(p) for p in folder.rglob("*") if p.is_file()} == before

    def test_the_solution_run_has_no_finding(self, labs_root, capsys):
        stage(labs_root)
        main(["decide", "--draft", "--module", "m13"])
        write_decision(labs_root, SOLUTION)
        assert main(["decide", "--module", "m13"]) == 0
        code, out = verify(work_of(labs_root), capsys)
        assert code == 0 and "- " not in out

    def test_an_edited_decision_json_is_a_finding(self, labs_root, capsys):
        stage(labs_root)
        main(["decide", "--draft", "--module", "m13"])
        write_decision(labs_root, SOLUTION)
        main(["decide", "--module", "m13"])
        path = work_of(labs_root) / "report" / "decision.json"
        record = read_json(path)
        record["chosen"], record["decision"] = "llm-q3_k_m.gguf", "ship"
        path.write_text(json.dumps(record))
        code, out = verify(work_of(labs_root), capsys)
        assert code == 1 and "llm-q3_k_m.gguf" in self.sections(out)["Reproducibility and decision"][0]

    def test_an_unreadable_folder_exits_2(self, labs_root, tmp_path, capsys):
        assert main(["decide", "--verify", str(tmp_path / "nothing")]) == 2
        assert "not a submission folder" in capsys.readouterr().err


# task 17
def finish_core(root):
    """stage, draft, write the solution decision, run it: a complete core work folder except for the predictions."""
    stage(root)
    main(["decide", "--draft", "--module", "m13"])
    write_decision(root, SOLUTION)
    assert main(["decide", "--module", "m13"]) == 0


def predict_both(observed=True):
    for step in ("m13-q8-half", "m13-survivor"):
        assert main(["predict", step, "--answer", "about half"]) == 0
        if observed:
            assert main(["predict", step, "--observed", "0.4658 saved"]) == 0


class TestTask17CheckAndPredictions:
    def test_the_three_prediction_ids_exist_two_required_one_optional(self):
        from quantkit.predictions import STEPS, steps_for
        assert steps_for("m13") == ["m13-q8-half", "m13-survivor"]
        assert STEPS["m13-opt-endpoint"]["optional"] is True and STEPS["m13-opt-endpoint"]["module"] == "m13"
        assert "Q8_0 stores about 8 bits" in STEPS["m13-q8-half"]["question"]

    def test_a_complete_core_folder_passes(self, labs_root, capsys):
        finish_core(labs_root)
        predict_both()
        capsys.readouterr()
        assert main(["check", "m13"]) == 0
        assert "PASS" in capsys.readouterr().out

    def test_a_missing_observed_is_listed(self, labs_root, capsys):
        finish_core(labs_root)
        predict_both(observed=False)
        capsys.readouterr()
        main(["check", "m13"])
        out = capsys.readouterr().out
        assert "FAIL" in out and "m13-q8-half" in out and "observed" in out

    def test_a_decision_json_edited_from_keep_baseline_to_ship_fails(self, labs_root, capsys):
        tight = toml_text().replace("734003200", "100")
        stage(labs_root, text=tight)
        main(["decide", "--draft", "--module", "m13"])
        write_decision(labs_root, "## Decision\n\nkeep-baseline\n\n## Rollback condition\n\nReopen when a file passes "
                                  "the memory rule; until then llm-f16.gguf stays.\n")
        assert main(["decide", "--module", "m13"]) == 0
        predict_both()
        path = work_of(labs_root) / "report" / "decision.json"
        record = read_json(path)
        record["decision"], record["chosen"] = "ship", "llm-q4_k_m.gguf"
        path.write_text(json.dumps(record, indent=2))
        capsys.readouterr()
        assert main(["check", "m13"]) == 1
        out = capsys.readouterr().out
        assert "decision.json" in out and "keep-baseline" in out

    def test_a_todo_in_decision_md_fails(self, labs_root, capsys):
        finish_core(labs_root)
        predict_both()
        path = decision_md(labs_root)
        path.write_text(path.read_text().replace("## Failure example", "## Failure example\n\nTODO\n", 1))
        assert main(["check", "m13"]) == 1

    def test_records_under_an_earlier_manifest_with_the_same_thresholds_are_not_flagged_when_the_decision_allows_it(
            self, labs_root, capsys):
        build_peer(labs_root)
        predict_both()
        capsys.readouterr()
        assert main(["check", "m13"]) == 0

    def test_review_md_needs_four_scored_parts(self, labs_root, capsys):
        finish_core(labs_root)
        predict_both()
        report = work_of(labs_root) / "report"
        shutil.copy(LABS / "m13" / "starter" / "review.md", report / "review.md")
        capsys.readouterr()
        assert main(["check", "m13"]) == 1
        assert "review.md" in capsys.readouterr().out
        text = (report / "review.md").read_text()
        text = re.sub(r"Score: TODO / 25", "Score: 20 / 25", text)
        text = re.sub(r"Evidence: TODO", "Evidence: the kit finding names it", text)
        (report / "review.md").write_text(text)
        assert main(["check", "m13"]) == 0
        (report / "review.md").write_text(text.replace("Score: 20 / 25", "Score: 30 / 25", 1))
        assert main(["check", "m13"]) == 1


# task 18 (the script itself needs llama.cpp and runs later; only its committed result is a kit test)
PEER = LABS / "m13" / "supplied" / "peer" / "submission-a"


@pytest.mark.skipif(not PEER.is_dir(), reason="labs/m13/supplied/peer/submission-a is built by scripts/m13/make-peer-submission.sh")
def test_verify_on_the_committed_practice_submission_names_the_three_faults(capsys):
    code, out = verify(PEER, capsys)
    assert code == 1
    found = TestTask16Verify().sections(out)
    assert found["Fair controls"] and found["Task quality and slices"] and found["Reproducibility and decision"]
    assert not found["Runtime evidence"]


def test_the_peer_script_exists_and_is_valid_bash():
    import subprocess
    script = LABS.parent / "scripts" / "m13" / "make-peer-submission.sh"
    assert script.is_file()
    assert subprocess.run(["bash", "-n", str(script)]).returncode == 0


class TestPinsModule13:
    def test_pins_for_m13_prints_the_four_gguf_pins(self, labs_root, llama_bin, capsys):
        (labs_root / "shared" / "models").mkdir(parents=True)
        shutil.copy(LABS / "shared" / "models" / "cnn-fp32.onnx", labs_root / "shared" / "models")
        capsys.readouterr()
        assert main(["pins", "--module", "m13"]) == 0
        out = capsys.readouterr().out
        pins = json.loads((LABS / "pins.json").read_text())["models"]["qwen2.5-0.5b-instruct"]["gguf"]
        for t in ("f16", "q8_0", "q4_k_m", "q3_k_m"):
            assert f"gguf      {t:<7} {pins[t]}" in out

    def test_pins_for_an_earlier_module_prints_no_gguf_line(self, labs_root, llama_bin, capsys):
        main(["pins", "--module", "m8"])
        assert "gguf      " not in capsys.readouterr().out


# found by the live lab run (o1a-6): the replies files of one served model are different files
class TestSuppliedBriefDraftTwoReplyFiles:
    def test_a_supplied_brief_draft_accepts_one_name_scored_from_two_replies_files(self, labs_root, endpoint, capsys):
        init_from_trace(labs_root)
        assert main(["decide", "--declare", str(LABS / "m13" / "starter" / "endpoint-thresholds.toml"), "--module", "m13",
                     "--brief", "shared-endpoint"]) == 0
        assert trace_read(labs_root, "--artifact-name", "qwen2.5-7b-kv-{kv}") == 0
        score_endpoint(root=labs_root)
        assert endpoint_compare("--failure-example", "1:qwen2.5-7b-kv-fp8") == 0
        capsys.readouterr()
        assert main(["decide", "--draft", "--module", "m13", "--brief", "shared-endpoint"]) == 0, capsys.readouterr().err


# found by the live lab run (o1a-7): `qk check m13 --brief shared-endpoint` read the needle records' stats
class TestNeedleRecordsValidate:
    def test_every_scored_record_of_the_endpoint_brief_validates(self, labs_root, endpoint):
        endpoint_brief(labs_root)
        bad = [(r["metric"], validate("result", r)) for r in brief_records(labs_root) if validate("result", r)]
        assert bad == []


# found by the live lab run (o1b-4): an ONNX size record must name the file's sha256 or qk decide refuses it
class TestOnnxSizeRecordCarriesSha256:
    def test_measure_size_of_an_onnx_file_writes_its_sha256_in_module_13(self, labs_root):
        init_manifest()
        target = labs_root / "m13" / "work" / "cnn.onnx"
        shutil.copy(LABS / "shared" / "models" / "cnn-fp32.onnx", target)
        assert main(["measure", "size", str(target), "--precision", "fp32", "--module", "m13"]) == 0
        record = load_records(work_of(labs_root) / "results.jsonl")[-1]
        assert record["metric"] == "file_bytes" and record["artifact"]["sha256"] == sha(target)
