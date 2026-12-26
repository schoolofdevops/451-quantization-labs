"""The shared GGUF builder (`build_gguf.py`) and the converter fetcher (`get_converter.py`).

Nothing is downloaded and no model is converted: the source archive is a tiny tar file written here, `uv` and
`llama-quantize` are small scripts placed first on PATH, and the converter is a script that writes a few bytes.
"""

import hashlib
import importlib.util
import io
import json
import sys
import tarfile
from pathlib import Path

import pytest

LABS = Path(__file__).resolve().parents[1]


def load(name):
    spec = importlib.util.spec_from_file_location(name, LABS / "shared" / "models" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def program(folder, name, body):
    path = Path(folder) / name
    path.write_text(f"#!{sys.executable}\n{body}")
    path.chmod(0o755)
    return path


def sha(data):
    return hashlib.sha256(data).hexdigest()


# ---- get_converter.py ------------------------------------------------------------------------------------

REQUIREMENTS = "requirements/requirements-convert_hf_to_gguf.txt"
ARCHIVE_FILES = {"convert_hf_to_gguf.py": "print('convert')\n", "conversion/qwen.py": "x = 1\n",
                 "gguf-py/gguf/__init__.py": "", REQUIREMENTS: "numpy\n", "src/llama.cpp": "int main() {}\n",
                 "README.md": "readme\n"}


def make_archive(path, files=None, top="llama.cpp-1.2.0", extra=None):
    with tarfile.open(path, "w:gz") as tar:
        for name, text in (files or ARCHIVE_FILES).items():
            data = text.encode()
            info = tarfile.TarInfo(f"{top}/{name}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        for info, data in (extra or []):
            tar.addfile(info, io.BytesIO(data))
    return Path(path)


@pytest.fixture
def fetcher(tmp_path, monkeypatch):
    """A `uv` that logs its arguments, an archive, a pins file that points at it, and a destination."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "uv-calls.jsonl"
    program(bin_dir, "uv", f"import json, sys\nopen({str(log)!r}, 'a').write(json.dumps(sys.argv[1:]) + '\\n')\n")
    monkeypatch.setenv("PATH", f"{bin_dir}:{__import__('os').environ['PATH']}")
    archive = make_archive(tmp_path / "src.tar.gz")

    def pins(sha256=None, keep=None, url=None):
        source = {"url": url or archive.as_uri(), "bytes": archive.stat().st_size,
                  "keep": keep or ["convert_hf_to_gguf.py", "conversion/", "gguf-py/", "requirements/"]}
        if sha256 is not False:
            source["sha256"] = sha256 or sha(archive.read_bytes())
        path = tmp_path / "pins.json"
        path.write_text(json.dumps({"tools": {"llama.cpp": {"version": "1.2.0", "source": source}}}))
        return path

    return {"archive": archive, "pins": pins, "log": log, "dest": tmp_path / "llama.cpp-v1.2.0", "bin": bin_dir}


def uv_calls(fetcher):
    return [json.loads(l) for l in fetcher["log"].read_text().splitlines()] if fetcher["log"].is_file() else []


def test_get_converter_keeps_only_the_listed_paths_and_drops_the_top_folder(fetcher, capsys):
    get = load("get_converter")
    assert get.main([str(fetcher["dest"]), "--pins", str(fetcher["pins"]())]) == 0
    dest = fetcher["dest"]
    assert (dest / "convert_hf_to_gguf.py").is_file() and (dest / "conversion" / "qwen.py").is_file()
    assert (dest / "gguf-py" / "gguf" / "__init__.py").is_file() and (dest / REQUIREMENTS).is_file()
    assert not (dest / "src").exists() and not (dest / "README.md").exists()


def test_get_converter_deletes_the_downloaded_archive_and_keeps_a_local_one(fetcher, tmp_path):
    get = load("get_converter")
    assert get.main([str(fetcher["dest"]), "--pins", str(fetcher["pins"]())]) == 0
    assert not list(fetcher["dest"].glob("*.tar.gz")) and not list(fetcher["dest"].glob("*.part"))
    other = tmp_path / "other"
    assert get.main([str(other), "--pins", str(fetcher["pins"]()), "--archive", str(fetcher["archive"])]) == 0
    assert fetcher["archive"].is_file()                                   # a file the caller gave is not deleted


def test_get_converter_refuses_an_archive_with_the_wrong_sha256_and_extracts_nothing(fetcher, capsys):
    get = load("get_converter")
    assert get.main([str(fetcher["dest"]), "--pins", str(fetcher["pins"]("0" * 64))]) == 2
    err = capsys.readouterr().err
    assert "sha256" in err and "does not match" in err
    assert not (fetcher["dest"] / "convert_hf_to_gguf.py").exists() and uv_calls(fetcher) == []


def test_get_converter_needs_a_pinned_sha256(fetcher, capsys):
    get = load("get_converter")
    assert get.main([str(fetcher["dest"]), "--pins", str(fetcher["pins"](False))]) == 2
    assert "sha256" in capsys.readouterr().err


def test_get_converter_needs_a_source_block(fetcher, tmp_path, capsys):
    get = load("get_converter")
    pins = tmp_path / "nosource.json"
    pins.write_text(json.dumps({"tools": {"llama.cpp": {"version": "1.2.0"}}}))
    assert get.main([str(fetcher["dest"]), "--pins", str(pins)]) == 2
    assert "source" in capsys.readouterr().err


def test_get_converter_builds_the_environment_with_uv_and_a_constraints_file(fetcher, capsys):
    get = load("get_converter")
    assert get.main([str(fetcher["dest"]), "--pins", str(fetcher["pins"]())]) == 0
    calls = uv_calls(fetcher)
    assert calls[0][:4] == ["venv", "--python", "3.12", str(fetcher["dest"] / ".venv")]
    install = calls[1]
    assert install[:2] == ["pip", "install"] and "-r" in install and "-c" in install
    assert install[install.index("-r") + 1] == str(fetcher["dest"] / REQUIREMENTS)
    constraints = Path(install[install.index("-c") + 1]).read_text()
    assert "gguf==0.19.0" in constraints and "torch==" in constraints and "transformers==" in constraints
    assert "converter: llama.cpp v1.2.0" in capsys.readouterr().out


def test_get_converter_is_idempotent_and_does_not_call_uv_twice(fetcher, capsys):
    get = load("get_converter")
    pins = str(fetcher["pins"]())
    (fetcher["dest"] / ".venv" / "bin").mkdir(parents=True)
    # `uv venv` is a stub here, so make the interpreter the real one's wrapper that a finished run would have
    (fetcher["dest"] / ".venv" / "bin" / "python").write_text("")
    assert get.main([str(fetcher["dest"]), "--pins", pins]) == 0
    first = len(uv_calls(fetcher))
    capsys.readouterr()
    assert get.main([str(fetcher["dest"]), "--pins", pins, "--archive", "/nonexistent.tar.gz"]) == 0
    assert len(uv_calls(fetcher)) == first
    assert "converter: llama.cpp v1.2.0" in capsys.readouterr().out


def test_get_converter_refuses_archive_members_that_leave_the_folder(fetcher, tmp_path, capsys):
    get = load("get_converter")
    evil = tarfile.TarInfo("llama.cpp-1.2.0/conversion/../../escape.py")
    evil.size = 3
    archive = make_archive(tmp_path / "evil.tar.gz", extra=[(evil, b"bad")])
    pins = tmp_path / "evilpins.json"
    pins.write_text(json.dumps({"tools": {"llama.cpp": {"version": "1.2.0", "source": {
        "url": archive.as_uri(), "sha256": sha(archive.read_bytes()), "keep": ["conversion/"]}}}}))
    assert get.main([str(fetcher["dest"]), "--pins", str(pins)]) == 2
    assert not (tmp_path / "escape.py").exists() and not (fetcher["dest"].parent / "escape.py").exists()


# ---- build_gguf.py ---------------------------------------------------------------------------------------

FAKE_CONVERTER = ("import sys\nargs = sys.argv[1:]\nout = args[args.index('--outfile') + 1]\n"
                  "assert args[args.index('--outtype') + 1] == 'f16'\n"
                  "open(out, 'wb').write(b'F16-FILE:' + open(args[0] + '/model.safetensors', 'rb').read())\n"
                  "open(out + '.calls', 'a').write('x')\n")
FAKE_QUANTIZE = ("import sys\nsrc, dst, kind = sys.argv[1:4]\n"
                 "open(dst, 'wb').write(kind.encode() + b':' + open(src, 'rb').read()[:12])\n"
                 "open(dst + '.calls', 'a').write('x')\n")


@pytest.fixture
def builder(tmp_path, monkeypatch):
    """A converter folder, a checkpoint, a fake llama-quantize and a pins file whose hashes the fakes produce."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    program(bin_dir, "llama-quantize", FAKE_QUANTIZE)
    monkeypatch.setenv("PATH", f"{bin_dir}:{__import__('os').environ['PATH']}")
    converter = tmp_path / "converter"
    (converter / ".venv" / "bin").mkdir(parents=True)
    wrapper = converter / ".venv" / "bin" / "python"
    wrapper.write_text(f"#!/bin/sh\nexec {sys.executable} \"$@\"\n")
    wrapper.chmod(0o755)
    (converter / "convert_hf_to_gguf.py").write_text(FAKE_CONVERTER)
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").write_bytes(b"weights-of-the-checkpoint")
    f16 = b"F16-FILE:" + b"weights-of-the-checkpoint"
    expected = {"f16": sha(f16), "q8_0": sha(b"Q8_0:" + f16[:12]), "q4_k_m": sha(b"Q4_K_M:" + f16[:12])}
    pins = tmp_path / "pins.json"
    pins.write_text(json.dumps({"models": {"qwen2.5-0.5b-instruct": {"gguf": expected}}}))
    return {"converter": converter, "checkpoint": checkpoint, "pins": pins, "expected": expected, "bin": bin_dir,
            "out": tmp_path / "out"}


def build(builder, *types, extra=()):
    module = load("build_gguf")
    return module.main([str(builder["out"]), *types, "--converter", str(builder["converter"]),
                        "--checkpoint", str(builder["checkpoint"]), "--pins", str(builder["pins"]), *extra])


def test_build_converts_then_quantizes_and_checks_each_sha256(builder, capsys):
    assert build(builder, "q8_0", "q4_k_m") == 0
    out = builder["out"]
    assert (out / "llm-f16.gguf").is_file() and (out / "llm-q8_0.gguf").is_file() and (out / "llm-q4_k_m.gguf").is_file()
    assert sha((out / "llm-q8_0.gguf").read_bytes()) == builder["expected"]["q8_0"]
    text = capsys.readouterr().out
    assert "llm-q8_0.gguf" in text and "matches pins.json" in text


def test_build_exits_2_on_a_sha256_mismatch_and_names_the_file(builder, capsys):
    pins = json.loads(builder["pins"].read_text())
    pins["models"]["qwen2.5-0.5b-instruct"]["gguf"]["q8_0"] = "0" * 64
    builder["pins"].write_text(json.dumps(pins))
    assert build(builder, "q8_0") == 2
    err = capsys.readouterr().err
    assert "llm-q8_0.gguf" in err and "does not match" in err and "llama.cpp version" in err


def test_build_can_continue_past_a_mismatch_when_asked(builder, capsys):
    pins = json.loads(builder["pins"].read_text())
    pins["models"]["qwen2.5-0.5b-instruct"]["gguf"]["q8_0"] = "0" * 64
    builder["pins"].write_text(json.dumps(pins))
    assert build(builder, "q8_0", extra=["--allow-mismatch"]) == 0
    assert "warning" in capsys.readouterr().err.lower()


def test_build_prints_the_sha256_of_a_file_with_no_pinned_value(builder, capsys):
    assert build(builder, "q8_0", "q3_k_m") == 0
    out = capsys.readouterr().out
    assert "llm-q3_k_m.gguf" in out and "no sha256 pinned" in out
    assert sha((builder["out"] / "llm-q3_k_m.gguf").read_bytes()) in out


def test_build_does_not_redo_a_file_that_already_matches(builder):
    assert build(builder, "q8_0") == 0
    assert build(builder, "q8_0") == 0
    out = builder["out"]
    assert (out / "llm-f16.gguf.calls").read_text() == "x" and (out / "llm-q8_0.gguf.calls").read_text() == "x"


def test_build_rebuilds_a_file_that_does_not_match(builder):
    assert build(builder, "q8_0") == 0
    (builder["out"] / "llm-q8_0.gguf").write_bytes(b"damaged")
    assert build(builder, "q8_0") == 0
    assert sha((builder["out"] / "llm-q8_0.gguf").read_bytes()) == builder["expected"]["q8_0"]


def test_build_asks_for_the_converter_when_it_is_missing(builder, tmp_path, capsys):
    module = load("build_gguf")
    code = module.main([str(builder["out"]), "q8_0", "--converter", str(tmp_path / "none"),
                        "--checkpoint", str(builder["checkpoint"]), "--pins", str(builder["pins"])])
    assert code == 2 and "get_converter.py" in capsys.readouterr().err


def test_build_needs_llama_quantize_and_a_known_type(builder, monkeypatch, tmp_path, capsys):
    assert build(builder, "q9_9") == 2
    assert "q9_9" in capsys.readouterr().err
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    assert build(builder, "q8_0") == 2
    assert "llama-quantize" in capsys.readouterr().err


def test_build_runs_the_converter_and_quantizer_with_a_scrubbed_environment(builder, monkeypatch, tmp_path):
    monkeypatch.setenv("QK_TEST_SECRET", "not-for-children")
    probe = ("import json, os, sys\n"
             f"json.dump(sorted(os.environ), open({str(tmp_path / 'env-keys.json')!r}, 'w'))\n")
    (builder["converter"] / "convert_hf_to_gguf.py").write_text(probe + FAKE_CONVERTER)
    assert build(builder, "f16") == 0
    keys = json.loads((tmp_path / "env-keys.json").read_text())
    assert "QK_TEST_SECRET" not in keys and "PATH" in keys
