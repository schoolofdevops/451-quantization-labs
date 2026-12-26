"""Kit additions first used in module 6: the FAQ data, encode, retrieval quality, latency by length, compare.

Unit tests use a tiny generated encoder (three INT64 inputs, a `last_hidden_state` output), a tiny
tokenizer and a 20-document corpus. Tests that need the real model are skipped when it is not cached.
"""

import hashlib
import importlib.util
import json
import re
import shutil
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from quantkit.cli import main
from quantkit.predictions import steps_for

LABS = Path(__file__).resolve().parents[1]
DIM = 16
WORD_ID = lambda i: 5 + i               # noqa: E731  word w<i> has this token id
REAL_MODEL = LABS / ".cache" / "models" / "minilm" / "onnx" / "model.onnx"


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _table():
    """Token embeddings: random for words, ones for [PAD] (so a padded mean would be wrong), zero for [CLS]/[SEP]."""
    table = np.random.default_rng(451).normal(size=(2100, DIM)).astype(np.float32)
    table[0] = 3.0
    table[101] = table[102] = 0.0
    return table


def _encoder(path):
    """input_ids, attention_mask, token_type_ids [batch, tokens] INT64 -> last_hidden_state [batch, tokens, DIM]."""
    inputs = [helper.make_tensor_value_info(n, TensorProto.INT64, ["batch", "tokens"])
              for n in ("input_ids", "attention_mask", "token_type_ids")]
    node = helper.make_node("Gather", ["table", "input_ids"], ["last_hidden_state"], axis=0)
    graph = helper.make_graph(
        [node], "toy-encoder", inputs,
        [helper.make_tensor_value_info("last_hidden_state", TensorProto.FLOAT, ["batch", "tokens", DIM])],
        initializer=[numpy_helper.from_array(_table(), name="table")])
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), str(path))
    return path


def _classifier(path):
    """input_ids, attention_mask -> logits [batch, 2]: 'good' adds to class 1, 'bad' to class 0."""
    table = np.zeros((2100, 2), dtype=np.float32)
    table[30] = [0, 1]
    table[31] = [1, 0]
    inputs = [helper.make_tensor_value_info(n, TensorProto.INT64, ["batch", "tokens"])
              for n in ("input_ids", "attention_mask")]
    nodes = [helper.make_node("Gather", ["table", "input_ids"], ["each"], axis=0),
             helper.make_node("ReduceSum", ["each", "axes"], ["logits"], keepdims=0)]
    graph = helper.make_graph(
        nodes, "toy-classifier", inputs,
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", 2])],
        initializer=[numpy_helper.from_array(table, name="table"),
                     numpy_helper.from_array(np.array([1], dtype=np.int64), name="axes")])
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), str(path))
    return path


def _tokenizer(path):
    """Words w0..w19 (ids 5..24), good (30), bad (31). Pads every input to 8 tokens, as the real file pads to 128."""
    vocab = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 101, "[SEP]": 102, "good": 30, "bad": 31}
    vocab.update({f"w{i}": WORD_ID(i) for i in range(20)})
    special = lambda token, i: {"id": i, "special": True, "content": token, "single_word": False,  # noqa: E731
                                "lstrip": False, "rstrip": False, "normalized": False}
    spec = {
        "version": "1.0", "truncation": {"max_length": 8, "strategy": "LongestFirst", "stride": 0},
        "padding": {"strategy": {"Fixed": 8}, "direction": "Right", "pad_to_multiple_of": None, "pad_id": 0,
                    "pad_type_id": 0, "pad_token": "[PAD]"},
        "added_tokens": [special("[PAD]", 0), special("[UNK]", 1), special("[CLS]", 101), special("[SEP]", 102)],
        "normalizer": {"type": "BertNormalizer", "clean_text": True, "handle_chinese_chars": True,
                       "strip_accents": None, "lowercase": True},
        "pre_tokenizer": {"type": "BertPreTokenizer"},
        "post_processor": {
            "type": "TemplateProcessing",
            "single": [{"SpecialToken": {"id": "[CLS]", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}},
                       {"SpecialToken": {"id": "[SEP]", "type_id": 0}}],
            "pair": [{"SpecialToken": {"id": "[CLS]", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}},
                     {"SpecialToken": {"id": "[SEP]", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 1}},
                     {"SpecialToken": {"id": "[SEP]", "type_id": 1}}],
            "special_tokens": {"[CLS]": {"id": "[CLS]", "ids": [101], "tokens": ["[CLS]"]},
                               "[SEP]": {"id": "[SEP]", "ids": [102], "tokens": ["[SEP]"]}}},
        "decoder": {"type": "WordPiece", "prefix": "##", "cleanup": True},
        "model": {"type": "WordPiece", "unk_token": "[UNK]", "continuing_subword_prefix": "##",
                  "max_input_chars_per_word": 100, "vocab": vocab},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(spec))
    return path


def _unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes("".join(json.dumps(r) + "\n" for r in rows).encode())
    return path


def _corpus():
    docs = [{"id": f"d{i:02d}", "text": f"w{i}" if i % 2 == 0 else f"w{i} w{i}"} for i in range(20)]
    queries = [{"id": f"q{j:02d}", "text": f"w{j}", "relevant": [f"d{j:02d}"]} for j in range(10)]
    queries[9]["relevant"] = ["d09", "d19"]
    return docs, queries


REVIEWS = [("good", 1), ("good good bad", 1), ("good bad bad", 1), ("bad", 0), ("bad bad good", 0), ("bad", 0)]


@pytest.fixture
def in_labs(labs_root, monkeypatch):
    """A labs tree with the FAQ data pinned, tokenizers cached and an m6 folder."""
    monkeypatch.chdir(labs_root)
    (labs_root / "m6").mkdir()
    docs, queries = _corpus()
    d = _write_jsonl(labs_root / "shared" / "data" / "faq" / "docs.jsonl", docs)
    q = _write_jsonl(labs_root / "shared" / "data" / "faq" / "queries.jsonl", queries)
    r = _write_jsonl(labs_root / "shared" / "data" / "reviews.jsonl", [{"text": t, "label": y} for t, y in REVIEWS])
    pins = json.loads((labs_root / "pins.json").read_text())
    pins["datasets"]["faq"] = {
        "source": "test", "revision": _sha(d.read_bytes() + q.read_bytes()), "licence": "test",
        "files": {"faq/docs.jsonl": _sha(d.read_bytes()), "faq/queries.jsonl": _sha(q.read_bytes()),
                  "reviews.jsonl": _sha(r.read_bytes())}}
    (labs_root / "pins.json").write_text(json.dumps(pins))
    (labs_root / ".cache" / "models" / "classifier").mkdir(parents=True)
    _tokenizer(labs_root / ".cache" / "models" / "classifier" / "tokenizer.json")
    return labs_root


def _init(extra=()):
    return main(["manifest", "init", "--module", "m6", "--model", "classifier", "--data", "faq",
                 "--test-split", "queries", "--test-count", "10", "--sequence-lengths", "4", "8",
                 "--runtime", "onnxruntime", "--device-id", "test-machine", "--warmup", "2",
                 "--repetitions", "5", *extra])


def _records(root, metric=None):
    path = root / "m6" / "work" / "results.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    return [r for r in rows if metric is None or r["metric"] == metric]


def _encode(root, encoder, out, precision="fp32"):
    return main(["encode", str(encoder), "--module", "m6", "--precision", precision, "--data", "faq",
                 "--out", str(out)])


def _expected_vectors(count):
    return _unit(_table()[[WORD_ID(i) for i in range(count)]])


# ---- the supplied data and its pins ------------------------------------------------------------

def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_committed_faq_files_match_the_pins():
    pins = json.loads((LABS / "pins.json").read_text())
    faq = pins["datasets"]["faq"]
    data = LABS / "shared" / "data"
    for name, expected in faq["files"].items():
        assert _sha((data / name).read_bytes()) == expected, name
    both = (data / "faq" / "docs.jsonl").read_bytes() + (data / "faq" / "queries.jsonl").read_bytes()
    assert _sha(both) == faq["revision"]


def test_committed_faq_has_120_documents_and_60_judged_queries():
    data = LABS / "shared" / "data"
    docs = [json.loads(line) for line in (data / "faq" / "docs.jsonl").read_text().splitlines()]
    queries = [json.loads(line) for line in (data / "faq" / "queries.jsonl").read_text().splitlines()]
    reviews = [json.loads(line) for line in (data / "reviews.jsonl").read_text().splitlines()]
    assert (len(docs), len(queries), len(reviews)) == (120, 60, 48)
    ids = {d["id"] for d in docs}
    assert all(set(q["relevant"]) <= ids and q["relevant"] for q in queries)
    assert {r["label"] for r in reviews} == {0, 1}


def test_pins_lists_the_encoder_and_the_faq(capsys):
    pins = json.loads((LABS / "pins.json").read_text())
    minilm = pins["models"]["minilm"]
    assert minilm["revision"] == "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
    assert minilm["files"] == ["onnx/model.onnx", "tokenizer.json"]
    assert set(minilm["sha256"]) == set(minilm["files"])


def test_faq_reader_checks_the_hash(in_labs):
    faq = _load_module("faq", LABS / "shared" / "data" / "faq.py")
    docs, queries = faq.load(in_labs)
    assert len(docs) == 20 and len(queries) == 10
    (in_labs / "shared" / "data" / "faq" / "docs.jsonl").write_text("{}\n")
    with pytest.raises(faq.DataError):
        faq.load_docs(in_labs)


def test_faq_documents_load_without_reading_the_queries(in_labs):
    faq = _load_module("faq", LABS / "shared" / "data" / "faq.py")
    (in_labs / "shared" / "data" / "faq" / "queries.jsonl").unlink()
    assert len(faq.load_docs(in_labs)) == 20


def test_fetch_checks_the_sha256_of_a_downloaded_file(tmp_path):
    fetch = _load_module("fetch", LABS / "shared" / "models" / "fetch.py")
    (tmp_path / "a.bin").write_bytes(b"abc")
    assert fetch.verify(tmp_path, "a.bin", _sha(b"abc"))
    assert not fetch.verify(tmp_path, "a.bin", _sha(b"abd"))
    assert fetch.verify(tmp_path, "a.bin", None)


def test_fetch_deletes_a_file_that_fails_its_checksum(tmp_path, monkeypatch, capsys):
    fetch = _load_module("fetch", LABS / "shared" / "models" / "fetch.py")
    pins = {"models": {"toy": {"repo": "x/y", "revision": "r", "files": ["f.bin"], "sha256": {"f.bin": _sha(b"good")}}}}
    (tmp_path / "pins.json").write_text(json.dumps(pins))
    monkeypatch.setattr(fetch, "LABS", tmp_path)
    calls = []

    def fake(repo, name, revision, local_dir, token):
        calls.append(token)
        Path(local_dir).mkdir(parents=True, exist_ok=True)
        (Path(local_dir) / name).write_bytes(b"tampered")

    monkeypatch.setattr(fetch, "hf_hub_download", fake)
    assert fetch.main(["toy"]) == 2
    assert not (tmp_path / ".cache" / "models" / "toy" / "f.bin").exists()
    assert calls == [False]                                  # anonymous: no token is sent
    assert "sha256" in capsys.readouterr().err


# ---- manifest and latency -----------------------------------------------------------------------

def test_manifest_records_the_sequence_lengths(in_labs):
    assert _init() == 0
    manifest = json.loads((in_labs / "m6" / "work" / "manifest.json").read_text())
    assert manifest["protocol"]["sequence_lengths"] == [4, 8]
    assert manifest["data"]["test"] == {"split": "queries", "count": 10}


def test_manifest_sequence_lengths_are_null_without_the_flag(in_labs):
    argv = ["manifest", "init", "--module", "m6", "--model", "classifier", "--data", "faq",
            "--runtime", "onnxruntime"]
    assert main(argv) == 0
    manifest = json.loads((in_labs / "m6" / "work" / "manifest.json").read_text())
    assert manifest["protocol"]["sequence_lengths"] is None


def test_make_input_feeds_every_input_of_a_text_model(tmp_path):
    import onnxruntime as ort
    from quantkit.measure.latency import make_input
    session = ort.InferenceSession(str(_encoder(tmp_path / "enc.onnx")), providers=["CPUExecutionProvider"])
    feed = make_input(session, 6)
    assert set(feed) == {"input_ids", "attention_mask", "token_type_ids"}
    assert feed["input_ids"].tolist()[0][0] == 101 and feed["input_ids"].tolist()[0][-1] == 102
    assert feed["input_ids"].dtype == np.int64 and len(feed["input_ids"][0]) == 6
    assert feed["attention_mask"].min() == 1 and feed["token_type_ids"].max() == 0
    session.run(None, feed)


def test_latency_writes_one_record_per_sequence_length(in_labs, capsys):
    _init()
    model = _encoder(in_labs / "m6" / "enc.onnx")
    assert main(["measure", "latency", str(model), "--module", "m6", "--precision", "fp32"]) == 0
    out = capsys.readouterr().out
    assert "seq:4" in out and "seq:8" in out
    rows = _records(in_labs, "latency_ms")
    assert [r["slice"] for r in rows] == ["seq:4", "seq:8"]
    assert all(r["stats"]["n"] == 5 for r in rows)
    assert len(_records(in_labs, "load_ms")) == 1


def test_latency_without_sequence_lengths_still_works_on_a_text_model(in_labs):
    main(["manifest", "init", "--module", "m6", "--model", "classifier", "--data", "faq",
          "--runtime", "onnxruntime", "--warmup", "1", "--repetitions", "3"])
    model = _encoder(in_labs / "m6" / "enc.onnx")
    assert main(["measure", "latency", str(model), "--module", "m6", "--precision", "fp32"]) == 0
    assert [r["slice"] for r in _records(in_labs, "latency_ms")] == [None]


# ---- size --by-op --baseline ---------------------------------------------------------------------

def _chain(path, ops):
    nodes, prev = [], "x"
    for i, op in enumerate(ops):
        nodes.append(helper.make_node(op, [prev], [f"t{i}"], name=f"n{i}"))
        prev = f"t{i}"
    graph = helper.make_graph(
        nodes, "chain", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info(prev, TensorProto.FLOAT, [1, 4])])
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), str(path))
    return path


def test_size_by_op_with_a_baseline_prints_both_counts(in_labs, capsys):
    _init()
    old = _chain(in_labs / "m6" / "old.onnx", ["Relu", "Relu", "Relu", "Neg"])
    new = _chain(in_labs / "m6" / "new.onnx", ["Relu", "Abs", "Abs"])
    assert main(["measure", "size", str(new), "--module", "m6", "--precision", "int8-dynamic", "--by-op",
                 "--baseline", str(old)]) == 0
    out = capsys.readouterr().out
    assert re.search(r"Relu\s+3\s+1", out)
    assert re.search(r"Abs\s+0\s+2", out)
    assert re.search(r"Neg\s+1\s+0", out)
    assert re.search(r"4 nodes in old.onnx, 3 nodes in new.onnx", out)
    sizes = {r["artifact"]["name"]: r["artifact"]["precision"] for r in _records(in_labs, "file_bytes")}
    assert sizes == {"new.onnx": "int8-dynamic", "old.onnx": "fp32"}


def test_size_by_op_names_the_operators_to_show(in_labs, capsys):
    _init()
    old = _chain(in_labs / "m6" / "old.onnx", ["Relu", "Neg"])
    new = _chain(in_labs / "m6" / "new.onnx", ["Relu", "Abs"])
    assert main(["measure", "size", str(new), "--module", "m6", "--precision", "int8-dynamic", "--by-op",
                 "--baseline", str(old), "--ops", "Relu,Neg"]) == 0
    out = capsys.readouterr().out
    assert "Relu" in out and "Neg" in out and "Abs" not in out


def test_size_by_op_without_a_baseline_is_unchanged(in_labs, capsys):
    _init()
    new = _chain(in_labs / "m6" / "new.onnx", ["Relu", "Abs"])
    assert main(["measure", "size", str(new), "--module", "m6", "--precision", "fp32", "--by-op"]) == 0
    out = capsys.readouterr().out
    assert "  Abs" in out and "2 nodes" in out and "baseline" not in out


def test_int8_is_an_accepted_precision_label(in_labs):
    _init()
    new = _chain(in_labs / "m6" / "new.onnx", ["Relu"])
    assert main(["measure", "size", str(new), "--module", "m6", "--precision", "int8"]) == 0


# ---- encode ---------------------------------------------------------------------------------------

def test_tokenizer_does_not_pad(in_labs):
    from quantkit.measure.encode import load_tokenizer
    tok = load_tokenizer(in_labs / ".cache" / "models" / "classifier" / "tokenizer.json")
    assert tok.encode("w1 w2").ids == [101, WORD_ID(1), WORD_ID(2), 102]


def test_encode_writes_unit_vectors_and_records(in_labs, capsys):
    _init()
    model = _encoder(in_labs / "m6" / "enc.onnx")
    out = in_labs / "m6" / "work" / "idx.npz"
    assert _encode(in_labs, model, out) == 0
    assert "encoded 20 documents, 16 values each, 1280 bytes" in capsys.readouterr().out
    with np.load(out) as data:
        assert data["vectors"].dtype == np.float32 and data["vectors"].shape == (20, DIM)
        assert data["ids"].tolist() == [f"d{i:02d}" for i in range(20)]
        # padded and unpadded documents share one batch; the mean ignores padding, so each vector is its word
        np.testing.assert_allclose(data["vectors"], _expected_vectors(20), atol=1e-5)
    encode_ms = _records(in_labs, "encode_ms")
    assert len(encode_ms) == 1 and encode_ms[0]["slice"] == "doc" and encode_ms[0]["stats"]["n"] == 20
    index_bytes = _records(in_labs, "index_bytes")
    assert [(r["value"], r["unit"], r["artifact"]["name"]) for r in index_bytes] == [(1280, "bytes", "idx.npz")]


def test_encode_needs_a_manifest(in_labs, capsys):
    model = _encoder(in_labs / "m6" / "enc.onnx")
    assert _encode(in_labs, model, in_labs / "idx.npz") == 2
    assert "manifest" in capsys.readouterr().err


def test_encode_rejects_a_model_without_input_ids(in_labs, capsys):
    _init()
    graph = helper.make_graph(
        [helper.make_node("Relu", ["x"], ["y"])], "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])])
    path = in_labs / "m6" / "bad.onnx"
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), str(path))
    assert _encode(in_labs, path, in_labs / "idx.npz") == 2
    assert "input_ids" in capsys.readouterr().err


def test_encode_reads_the_documents_only(in_labs):
    _init()
    (in_labs / "shared" / "data" / "faq" / "queries.jsonl").unlink()
    assert _encode(in_labs, _encoder(in_labs / "m6" / "enc.onnx"), in_labs / "m6" / "idx.npz") == 0


# ---- quality on the FAQ ---------------------------------------------------------------------------

def _expected_recall(vectors):
    """Reference Recall@5 for the toy corpus, written independently of the kit."""
    docs, queries = _corpus()
    ids = [d["id"] for d in docs]
    found = []
    for q in queries:
        j = int(q["text"][1:])
        scores = vectors @ _expected_vectors(j + 1)[j]
        top = [ids[k] for k in np.argsort(-scores, kind="stable")[:5]]
        found.append(len(set(q["relevant"]) & set(top)) / len(q["relevant"]))
    return float(np.mean(found))


def _quality(model, index, precision="fp32", *extra):
    return main(["measure", "quality", str(model), "--module", "m6", "--precision", precision, "--data", "faq",
                 "--index", str(index), *extra])


@pytest.fixture
def float_index(in_labs):
    _init()
    model = _encoder(in_labs / "m6" / "enc.onnx")
    out = in_labs / "m6" / "work" / "faq-fp32-fp32.npz"
    assert _encode(in_labs, model, out) == 0
    return model, out


def _compress(source, out, unsigned=False):
    with np.load(source) as data:
        vectors = data["vectors"]
    scale = np.float32(np.abs(vectors).max() / 127)
    codes = np.round(vectors / scale).astype(np.int64)
    codes = codes.astype(np.uint8) if unsigned else codes.astype(np.int8)
    np.savez(out, codes=codes, scale=scale, zero_point=np.int8(0))
    return out


def test_quality_reports_recall_at_5_and_records_it(float_index, in_labs, capsys):
    model, index = float_index
    capsys.readouterr()
    assert _quality(model, index) == 0
    out = capsys.readouterr().out
    expected = _expected_recall(_expected_vectors(20))
    assert 0 < expected < 1                                  # one query has a second relevant entry
    assert f"Recall@5 {expected:.4f} on 10 queries" in out
    rows = {r["metric"]: r for r in _records(in_labs) if r["artifact"]["name"] == index.name}
    assert rows["recall_at_5"]["value"] == pytest.approx(expected)
    assert rows["recall_at_5"]["unit"] == "fraction" and rows["recall_at_5"]["artifact"]["precision"] == "fp32"
    assert "enc.onnx" in rows["recall_at_5"]["note"] and "10 queries" in rows["recall_at_5"]["note"]
    query_times = [r for r in _records(in_labs, "encode_ms") if r["slice"] == "query"]
    assert query_times[0]["stats"]["n"] == 10
    assert [r["value"] for r in _records(in_labs, "index_bytes")][-1] == 1280


def test_quality_with_a_signed_int8_index_matches_float(float_index, in_labs, capsys):
    model, index = float_index
    small = _compress(index, in_labs / "m6" / "work" / "faq-fp32-int8.npz")
    capsys.readouterr()
    assert _quality(model, small, "int8") == 0
    assert f"Recall@5 {_expected_recall(_expected_vectors(20)):.4f}" in capsys.readouterr().out
    last = [r for r in _records(in_labs, "index_bytes") if r["artifact"]["name"] == small.name][-1]
    assert last["value"] == 20 * DIM + 4                      # codes plus one FP32 scale; a zero point of 0 is free
    assert last["artifact"]["precision"] == "int8"


def test_a_nonzero_zero_point_is_counted_in_index_bytes(float_index, in_labs):
    model, index = float_index
    with np.load(index) as data:
        vectors = data["vectors"]
    np.savez(in_labs / "m6" / "work" / "asym.npz", codes=(np.round(vectors * 100) + 7).astype(np.int16),
             scale=np.float32(0.01), zero_point=np.int16(7))
    assert _quality(model, in_labs / "m6" / "work" / "asym.npz", "int8") == 0
    last = [r for r in _records(in_labs, "index_bytes") if r["artifact"]["name"] == "asym.npz"][-1]
    assert last["value"] == 20 * DIM * 2 + 4 + 2


def test_unsigned_codes_break_retrieval_and_the_drop_check_exits_1(float_index, in_labs, capsys):
    model, index = float_index
    broken = _compress(index, in_labs / "m6" / "work" / "faq-fp32-int8.npz", unsigned=True)
    capsys.readouterr()
    code = _quality(model, broken, "int8", "--baseline", str(model), "--baseline-index", str(index),
                    "--drop-at-most", "0.02")
    out = capsys.readouterr().out
    assert code == 1 and "FAIL" in out
    value = [r["value"] for r in _records(in_labs, "recall_at_5") if r["artifact"]["name"] == broken.name][-1]
    assert value < 0.6


def test_the_drop_check_passes_when_nothing_dropped(float_index, in_labs, capsys):
    model, index = float_index
    good = _compress(index, in_labs / "m6" / "work" / "faq-fp32-int8.npz")
    capsys.readouterr()
    assert _quality(model, good, "int8", "--baseline", str(model), "--baseline-index", str(index),
                    "--drop-at-most", "0.02") == 0
    assert "PASS" in capsys.readouterr().out


def test_baseline_comparison_lines(float_index, in_labs, capsys):
    model, index = float_index
    capsys.readouterr()
    assert _quality(model, index, "fp32", "--baseline", str(model), "--baseline-index", str(index)) == 0
    out = capsys.readouterr().out
    assert "cosine mean 1.0000  min 1.0000" in out
    assert "top-1 same 10 of 10" in out
    assert "identical top-5 lists 10 of 10" in out
    assert "lost a relevant entry from the top 5: none" in out


def test_quality_names_the_queries_that_lost_a_hit(float_index, in_labs, capsys):
    model, index = float_index
    with np.load(index) as data:
        vectors = data["vectors"].copy()
    vectors[9] = -vectors[9]                                  # q09's first relevant entry now scores lowest
    other = in_labs / "m6" / "work" / "other.npz"
    np.savez(other, vectors=vectors, ids=np.array([f"d{i:02d}" for i in range(20)]))
    capsys.readouterr()
    assert _quality(model, other, "fp32", "--baseline", str(model), "--baseline-index", str(index)) == 0
    assert "lost a relevant entry from the top 5: q09" in capsys.readouterr().out


def test_show_prints_the_ranks_of_the_relevant_entries(float_index, in_labs, capsys):
    model, index = float_index
    capsys.readouterr()
    assert _quality(model, index, "fp32", "--baseline", str(model), "--baseline-index", str(index),
                    "--show", "q09") == 0
    out = capsys.readouterr().out
    assert "q09" in out and "w9" in out and "d09" in out and "d19" in out
    assert re.search(r"d09\s+rank\s+1\b", out)
    assert "rank 5" in out and "rank 6" in out


def test_show_an_unknown_query_exits_2(float_index, capsys):
    model, index = float_index
    assert _quality(model, index, "fp32", "--show", "q99") == 2


def test_baseline_needs_a_baseline_index(float_index, capsys):
    model, index = float_index
    assert _quality(model, index, "fp32", "--baseline", str(model)) == 2
    assert "--baseline-index" in capsys.readouterr().err


def test_faq_quality_needs_an_index(in_labs, capsys):
    _init()
    model = _encoder(in_labs / "m6" / "enc.onnx")
    code = main(["measure", "quality", str(model), "--module", "m6", "--precision", "fp32", "--data", "faq"])
    assert code == 2 and "--index" in capsys.readouterr().err


def test_an_index_for_another_corpus_exits_2(float_index, in_labs, capsys):
    model, index = float_index
    short = in_labs / "m6" / "work" / "short.npz"
    np.savez(short, vectors=np.load(index)["vectors"][:5])
    assert _quality(model, short) == 2
    assert "5 rows" in capsys.readouterr().err


def test_quality_reads_the_queries_through_the_pinned_hash(float_index, in_labs, capsys):
    model, index = float_index
    (in_labs / "shared" / "data" / "faq" / "queries.jsonl").write_text("{}\n")
    assert _quality(model, index) == 2
    assert "sha256" in capsys.readouterr().err


# ---- quality on the review sentences (optional section) --------------------------------------------

def test_reviews_quality_records_macro_f1_and_accuracy(in_labs, capsys):
    _init()
    model = _classifier(in_labs / "m6" / "clf.onnx")
    code = main(["measure", "quality", str(model), "--module", "m6", "--precision", "fp32", "--data", "reviews"])
    assert code == 0
    assert "macro_f1 0.8286" in capsys.readouterr().out
    f1 = _records(in_labs, "macro_f1")[0]
    assert f1["value"] == pytest.approx(0.828571, abs=1e-5) and f1["unit"] == "fraction"
    assert _records(in_labs, "accuracy")[0]["value"] == pytest.approx(5 / 6)


# ---- compare --------------------------------------------------------------------------------------

def _four_indexes(in_labs, model, index):
    work = in_labs / "m6" / "work"
    small = _compress(index, work / "faq-fp32-int8.npz")
    for path, precision in ((index, "fp32"), (small, "int8")):
        assert _quality(model, path, precision) == 0
    return [index, small]


def test_compare_joins_index_columns(float_index, in_labs, capsys):
    model, index = float_index
    first, second = _four_indexes(in_labs, model, index)
    capsys.readouterr()
    assert main(["compare", str(first), str(second), "--module", "m6"]) == 0
    out = capsys.readouterr().out
    header = next(line for line in out.splitlines() if "index_bytes" in line)
    for column in ("index", "encoder", "index_bytes", "smaller", "recall_at_5", "delta", "encode_ms"):
        assert column in header
    assert re.search(r"faq-fp32-int8\.npz\s+enc\.onnx\s+324\s+3\.95x\s+\d\.\d{4}\s+[+-]0\.0000", out)
    comparison = json.loads((in_labs / "m6" / "work" / "report" / "comparison.json").read_text())
    metrics = {(r["artifact"], r["metric"], r["slice"]) for r in comparison["rows"]}
    assert ("faq-fp32-int8.npz", "recall_at_5", None) in metrics
    assert ("faq-fp32-int8.npz", "index_bytes", None) in metrics
    assert ("faq-fp32-int8.npz", "encode_ms", "query") in metrics


# ---- predictions and the check -----------------------------------------------------------------------

def test_m6_predictions_are_registered_and_required():
    assert steps_for("m6") == ["m6-encoder-topk", "m6-seq-speed"]


def test_predict_round_trip_for_an_m6_step(in_labs, capsys):
    assert main(["predict", "m6-seq-speed", "--answer", "faster at 8, slower at 128"]) == 0
    assert main(["predict", "m6-seq-speed", "--observed", "faster at 8, slower at 128"]) == 0


def test_check_m6_needs_four_index_files_and_both_predictions(float_index, in_labs, capsys):
    model, index = float_index
    _four_indexes(in_labs, model, index)
    capsys.readouterr()
    assert main(["check", "m6"]) == 1
    out = capsys.readouterr().out
    assert "recall_at_5 records for four index files" in out
    assert "m6-encoder-topk" in out and "m6-seq-speed" in out


def test_check_m6_passes_with_everything_in_place(float_index, in_labs, capsys):
    model, index = float_index
    work = in_labs / "m6" / "work"
    pairs = [(index, "fp32"), (_compress(index, work / "a.npz"), "int8"),
             (_compress(index, work / "b.npz"), "int8"), (_compress(index, work / "c.npz"), "int8")]
    for path, precision in pairs:
        assert _quality(model, path, precision) == 0
    for step in ("m6-encoder-topk", "m6-seq-speed"):
        main(["predict", step, "--answer", "10"])
        main(["predict", step, "--observed", "10"])
    capsys.readouterr()
    assert main(["check", "m6"]) == 0


# ---- the real model (skipped when it is not cached) ------------------------------------------------

@pytest.fixture
def real_tree(tmp_path, monkeypatch):
    if not REAL_MODEL.is_file():
        pytest.skip("the MiniLM encoder is not cached: run `bash m6/setup.sh`")
    shutil.copy(LABS / "pins.json", tmp_path / "pins.json")
    (tmp_path / "shared").symlink_to(LABS / "shared")
    (tmp_path / ".cache").symlink_to(LABS / ".cache")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_real_encoder_on_the_real_faq(real_tree, capsys):
    argv = ["manifest", "init", "--module", "m6", "--model", "minilm", "--data", "faq", "--test-split", "queries",
            "--test-count", "60", "--sequence-lengths", "8", "32", "--runtime", "onnxruntime",
            "--provider", "CPUExecutionProvider"]
    assert main(argv) == 0
    out = real_tree / "m6" / "work" / "faq-fp32-fp32.npz"
    assert _encode(real_tree, REAL_MODEL, out) == 0
    assert "encoded 120 documents, 384 values each, 184320 bytes" in capsys.readouterr().out
    assert _quality(REAL_MODEL, out) == 0
    assert "Recall@5 0.9500 on 60 queries" in capsys.readouterr().out


def test_real_encoder_dynamic_quantization_moves_one_hit(real_tree, capsys):
    from onnxruntime.quantization import QuantType, quantize_dynamic
    main(["manifest", "init", "--module", "m6", "--model", "minilm", "--data", "faq", "--test-split", "queries",
          "--test-count", "60", "--runtime", "onnxruntime"])
    int8 = real_tree / "m6" / "minilm-int8-dynamic.onnx"
    quantize_dynamic(str(REAL_MODEL), str(int8), weight_type=QuantType.QInt8)
    assert int8.stat().st_size == 22_903_734
    index = real_tree / "m6" / "work" / "faq-int8-fp32.npz"
    assert _encode(real_tree, int8, index, "int8-dynamic") == 0
    capsys.readouterr()
    assert _quality(int8, index, "int8-dynamic") == 0
    assert "Recall@5 0.9417" in capsys.readouterr().out
