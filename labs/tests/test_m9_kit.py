"""Kit additions first used in module 9: the full-range grid, the toy mechanisms (RTN, GPTQ, AWQ, SmoothQuant), the
calibration and tuning text sets, `qk ref two-input`, `qk ref methods`, `qk ref smooth`, `qk compare --layer` and
`--records`, safetensors sizes, the m9 predictions and `qk check m9`.

No test downloads anything or needs torch. Layer tests use small seeded random matrices, the two-input example and a
matrix with planted large input channels. The extraction script's pure parts (text sets, overlap, meta) are tested
without running a model.
"""

import hashlib
import importlib.util
import json
import re
import shutil
import struct
from pathlib import Path

import numpy as np
import pytest

from quantkit.cli import PRECISIONS, main
from quantkit.data import invoices
from quantkit.ref import methods
from quantkit.ref.granularity import quantize_groups

LABS = Path(__file__).resolve().parents[1]
BANNED = re.compile(r"\b(rung|spine|shape)\b", re.IGNORECASE)


# ---- quantize_groups(full_range=True) ------------------------------------------------------------------------

def test_default_grid_is_unchanged_codes_minus_seven_to_seven():
    w = np.array([[7.0, -7.0, 3.4, 0.0]], dtype=np.float32)
    rebuilt, count = quantize_groups(w, 4, 4)
    assert count == 1 and rebuilt.tolist() == [[7.0, -7.0, 3.0, 0.0]]          # scale 1.0 (max / 7)


def test_full_range_scale_is_max_over_seven_and_a_half_and_a_positive_tie_clips_to_seven():
    w = np.array([[7.5, 0.4, -0.4, 0.0]], dtype=np.float32)                   # scale 1.0; 7.5 rounds to 8 and clips to 7
    rebuilt, count = quantize_groups(w, 4, 4, full_range=True)
    assert count == 1 and rebuilt.tolist() == [[7.0, 0.0, -0.0, 0.0]]


def test_full_range_negative_end_reaches_minus_eight():
    w = np.array([[-7.5, 1.0, 0.0, 0.0]], dtype=np.float32)
    rebuilt, _ = quantize_groups(w, 4, 4, full_range=True)
    assert rebuilt[0, 0] == -8.0 and rebuilt[0, 1] == 1.0


def test_full_range_rounds_in_float32_not_float64():
    # The largest value sits on a tie in float32 (-7.5 after the division) and just inside -7.5 in float64.
    row = np.array([[-0.03788574039936066, -0.304337739944458, -1.0479265451431274, -0.396190345287323,
                     -1.0913288593292236, -1.3552087545394897, 0.2247857302427292, -1.1093499660491943]],
                   dtype=np.float32)
    scale = np.float32(np.abs(row).max() / np.float32(7.5))
    assert np.round(row.astype(np.float64) / np.float64(scale)).min() == -7        # float64 would pick -7
    rebuilt, _ = quantize_groups(row, 4, 8, full_range=True)
    assert np.isclose(rebuilt[0, 5], -8 * scale)                                  # the function gives float32's -8
    assert rebuilt.dtype == np.float32


def test_full_range_all_zero_group_has_scale_one_and_stays_zero():
    rebuilt, _ = quantize_groups(np.zeros((1, 4), dtype=np.float32), 4, 4, full_range=True)
    assert not rebuilt.any()


# ---- the toy mechanisms ---------------------------------------------------------------------------------------

def _correlated_layer(seed=7, out=24, inp=64, rows=600):
    rng = np.random.default_rng(seed)
    mix = rng.normal(size=(inp, inp)).astype(np.float32) * 0.3 + np.eye(inp, dtype=np.float32)
    x = (rng.normal(size=(rows, inp)).astype(np.float32) @ mix)
    w = (rng.normal(size=(out, inp)) * 0.1).astype(np.float32)
    return w, x


def _planted(seed=3, out=16, inp=256, rows=400):
    """A 16 x 256 layer whose inputs 5 and 70 are 40 times larger than the rest."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(rows, inp)).astype(np.float32)
    x[:, [5, 70]] *= 40
    w = (rng.normal(size=(out, inp)) * 0.1).astype(np.float32)
    return w, x


def test_rtn_is_the_full_range_grid_of_quantize_groups():
    w, _ = _correlated_layer()
    assert np.array_equal(methods.rtn(w, group_size=32), quantize_groups(w, 4, 32, full_range=True)[0])


def test_gptq_moves_the_lost_weight_onto_the_correlated_input_hand_checked():
    # Inputs with covariance [[1, .5], [.5, 1]]. Weights [0.4, 0.4] on a whole-number grid.
    # Rounding the first weight to 0 loses 0.4; GPTQ adds c * 0.4 = 0.2 to the second weight (0.6), which rounds to 1.
    a, b = np.sqrt(1.5), np.sqrt(0.5)
    x = np.array([[a, a], [-a, -a], [b, -b], [-b, b]])
    assert np.allclose(x.T @ x / 4, [[1, .5], [.5, 1]])
    w = np.array([[0.4, 0.4]], dtype=np.float32)
    assert methods.gptq(w, x, group_size=2, damp=0.0, step=1.0).tolist() == [[0.0, 1.0]]
    assert np.round(w).tolist() == [[0.0, 0.0]]


def test_two_input_example_rtn_gives_zero_zero_and_gptq_zero_one():
    x, w = methods.two_input()
    assert x.shape == (2000, 2) and w.tolist() == [[0.4, 0.4]]
    assert round(float(np.corrcoef(x.T)[0, 1]), 3) == 0.995
    assert methods.rtn_step(w, 1.0).tolist() == [[0.0, 0.0]]
    assert methods.gptq(w, x, group_size=2, damp=0.0, step=1.0).tolist() == [[0.0, 1.0]]
    mse_rtn = methods.output_mse(w, methods.rtn_step(w, 1.0), x)
    mse_gptq = methods.output_mse(w, methods.gptq(w, x, group_size=2, damp=0.0, step=1.0), x)
    assert round(mse_rtn, 4) == 0.6530 and round(mse_gptq, 4) == 0.0445          # out/29-two-input.out
    assert abs(mse_rtn - float(np.var(x @ w[0]))) / mse_rtn < 0.01             # rounding left only noise: the layer is gone


def test_gptq_beats_rtn_on_output_error_and_loses_on_weight_error_on_a_correlated_layer():
    w, x = _correlated_layer()
    r, g = methods.rtn(w, 32), methods.gptq(w, x, group_size=32)
    assert methods.output_sqnr_db(w, g, x) > methods.output_sqnr_db(w, r, x) + 1.0
    assert float(np.mean((w - g) ** 2)) > float(np.mean((w - r) ** 2))


def test_gptq_is_fitted_to_its_data():
    w, x = _correlated_layer()
    other = np.random.default_rng(99).normal(size=(600, 64)).astype(np.float32)          # uncorrelated inputs
    g = methods.gptq(w, x, group_size=32)
    assert methods.output_sqnr_db(w, g, other) < methods.output_sqnr_db(w, methods.rtn(w, 32), other)


def test_apply_scale_multiplies_the_weight_and_divides_the_input():
    w = np.array([[1.0, 2.0]]); x = np.array([[4.0, 8.0]]); s = np.array([2.0, 4.0])
    ws, xs = methods.apply_scale(w, x, s)
    assert ws.tolist() == [[2.0, 8.0]] and xs.tolist() == [[2.0, 2.0]]


def test_equivalence_is_below_1e_12_for_the_right_scaling_and_above_1e_3_for_the_broken_one():
    w, x = _planted()
    s = methods.awq_scales(x, 0.5)
    right_abs, right_rel = methods.equivalence(w, x, s, methods.apply_scale)
    assert right_rel < 1e-12
    broken = lambda w_, x_, s_: (w_ * s_, x_)
    assert methods.equivalence(w, x, s, broken)[1] > 1e-3


def test_awq_with_alpha_zero_equals_rtn_exactly():
    w, x = _correlated_layer()
    w_eff, alpha, s = methods.awq(w, x, group_size=32, grid=1)
    assert alpha == 0.0 and np.allclose(s, 1.0) and np.array_equal(w_eff, methods.rtn(w, 32))


def test_awq_search_keeps_the_error_no_larger_than_rtns_and_picks_a_positive_alpha_for_planted_channels():
    w, x = _planted()
    w_eff, alpha, s = methods.awq(w, x, group_size=64)
    assert alpha > 0 and s[5] > s[0] and s[70] > s[0]
    assert methods.output_sqnr_db(w, w_eff, x) >= methods.output_sqnr_db(w, methods.rtn(w, 64), x)


def test_smooth_scales_lower_the_largest_to_median_ratio_of_the_planted_channels():
    w, x = _planted()
    ratio = lambda a: float(np.abs(a).max(0).max() / np.median(np.abs(a).max(0)))
    before = ratio(x)
    prev = before
    for alpha in (0.3, 0.5, 0.8):
        s = methods.smooth_scales(w, x, alpha)
        now = ratio(x / s)
        assert now < prev
        prev = now
    assert prev < before / 3


def test_smooth_scales_follow_equation_4_hand_checked():
    w = np.array([[0.5, 2.0], [-1.0, 1.0]]); x = np.array([[4.0, -1.0], [-2.0, 3.0]])
    s = methods.smooth_scales(w, x, 0.5)       # max|x| = [4, 3], max|w| = [1, 2]: s = 4**.5 / 1**.5, 3**.5 / 2**.5
    assert np.allclose(s, [2.0, np.sqrt(1.5)])


def test_w8a8_smoothing_helps_when_a_few_input_channels_are_large():
    w, x = _planted()
    plain = methods.w8a8_sqnr_db(w, x, x)
    s = methods.smooth_scales(w, x, 0.5)
    assert methods.w8a8_sqnr_db(w * s, x / s, x, w) > plain


def test_output_sqnr_is_infinite_free_and_matches_the_definition():
    w = np.array([[1.0, 0.0]], dtype=np.float32); x = np.array([[1.0, 1.0], [2.0, 0.0]], dtype=np.float32)
    wq = np.array([[0.9, 0.0]], dtype=np.float32)       # y = [1, 2]; error [0.1, 0.2]
    assert abs(methods.output_sqnr_db(w, wq, x) - (-10 * np.log10(0.05 / 5))) < 1e-4


# ---- calibration and tuning text sets (shared/data/calibration.py) -----------------------------------------------

def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, LABS / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def calibration():
    return _load("shared/data/calibration.py", "calibration")


def _user_text(chat_text):
    return chat_text.split("<|im_start|>user\n", 1)[1].split("<|im_end|>", 1)[0]


def test_invoice_set_is_chat_wrapped_with_the_system_message_and_the_gold_answer(calibration):
    row = calibration.invoice_set(3, 9001, with_answer=True)[0]
    assert row.startswith("<|im_start|>system\n" + invoices().SYSTEM + "<|im_end|>\n<|im_start|>user\n")
    assert row.endswith("<|im_end|>") and "<|im_start|>assistant\n{" in row
    answer = json.loads(row.split("<|im_start|>assistant\n", 1)[1][:-len("<|im_end|>")])
    assert set(answer) == {"invoice", "amount", "currency", "due_date"}


def test_invoice_set_without_the_answer_ends_at_the_assistant_turn(calibration):
    rows = calibration.invoice_set(24, 9003, with_answer=False)
    assert len(rows) == 24 and all(r.endswith("<|im_start|>assistant\n") for r in rows)
    assert rows == calibration.invoice_set(24, 9003, with_answer=False)               # seeded
    assert rows != calibration.invoice_set(24, 9004, with_answer=False)


def test_calibration_and_tuning_invoice_texts_never_overlap_the_24_test_messages(calibration):
    test_texts = {m["text"] for m in invoices().load_messages()}
    assert len(test_texts) == 24
    for seed, n in ((9001, 128), (9003, 24)):
        used = {_user_text(r) for r in calibration.invoice_set(n, seed, with_answer=False)}
        assert len(used) > 12 and not used & test_texts, f"seed {seed} reuses a test message"


def test_the_two_invoice_sets_do_not_share_a_message(calibration):
    a = {_user_text(r) for r in calibration.invoice_set(128, 9001, with_answer=True)}
    b = {_user_text(r) for r in calibration.invoice_set(24, 9003, with_answer=False)}
    assert not a & b


def test_wiki_set_cuts_chunks_of_200_words_from_the_text_and_is_seeded(calibration):
    text = " ".join(f"w{i}" for i in range(5000))
    chunks = calibration.wiki_set(text, 5, 9002)
    assert len(chunks) == 5 and all(len(c.split()) == 200 for c in chunks)
    assert chunks == calibration.wiki_set(text, 5, 9002) and chunks != calibration.wiki_set(text, 5, 9004)
    assert all(c in text for c in chunks)


def test_chat_wraps_one_message_the_way_the_invoice_prompts_are(calibration):
    msg = invoices().load_messages()[2]["text"]
    assert calibration.chat(msg) == ("<|im_start|>system\n" + invoices().SYSTEM + "<|im_end|>\n<|im_start|>user\n"
                                     + msg + "<|im_end|>\n<|im_start|>assistant\n")


# ---- extract_activations.py: the parts that need no model --------------------------------------------------------

@pytest.fixture(scope="module")
def extract():
    return _load("shared/models/extract_activations.py", "extract_activations")


def test_text_sets_have_the_planned_sizes_and_seeds(extract):
    wiki = " ".join(f"w{i}" for i in range(8000))
    sets = extract.text_sets(wiki)
    assert list(sets) == ["invoice", "wiki", "tuning_invoice", "tuning_wiki"]
    assert [len(sets[k]) for k in sets] == [128, 128, 24, 128]
    assert sets["invoice"][0].endswith("<|im_end|>") and sets["tuning_invoice"][0].endswith("<|im_start|>assistant\n")
    assert sets["wiki"] != sets["tuning_wiki"]


def test_set_hash_is_a_sha256_of_the_texts_and_changes_with_them(extract):
    assert re.fullmatch(r"[0-9a-f]{64}", extract.set_hash(["a", "b"]))
    assert extract.set_hash(["a", "b"]) == extract.set_hash(["a", "b"]) != extract.set_hash(["a", "c"])


def test_meta_names_the_checkpoint_layer_rows_hashes_and_versions(extract):
    meta = json.loads(extract.make_meta("abc123", "model.layers.12.self_attn.q_proj",
                                        {"x_invoice": 4096}, {"invoice": "h"}, {"torch": "2.11.0"}))
    assert meta["revision"] == "abc123" and meta["layer"].endswith("q_proj") and meta["rows"] == {"x_invoice": 4096}
    assert meta["text_sha256"] == {"invoice": "h"} and meta["versions"] == {"torch": "2.11.0"}


def test_subsample_keeps_a_small_set_whole_and_draws_4096_rows_seeded_from_a_large_one(extract):
    small = np.arange(30).reshape(10, 3)
    assert extract.subsample(small, np.random.default_rng(451)) is small
    big = np.arange(10000 * 2).reshape(10000, 2)
    a = extract.subsample(big, np.random.default_rng(451)); b = extract.subsample(big, np.random.default_rng(451))
    assert a.shape == (4096, 2) and np.array_equal(a, b) and len({tuple(r) for r in a}) == 4096


# ---- get_wikitext.py -------------------------------------------------------------------------------------------

def test_get_wikitext_keeps_only_the_named_file_and_refuses_a_wrong_hash(tmp_path):
    import io
    import zipfile
    gw = _load("shared/data/get_wikitext.py", "get_wikitext")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        z.writestr("wikitext-2-raw/wiki.train.raw", "hello train")
        z.writestr("wikitext-2-raw/wiki.test.raw", "hello test")
    data = buffer.getvalue()
    pin = {"revision": hashlib.sha256(data).hexdigest(),
           "files": {"wiki.train.raw": hashlib.sha256(b"hello train").hexdigest(),
                     "wiki.test.raw": hashlib.sha256(b"hello test").hexdigest()}}
    path = gw.keep(data, "wiki.train.raw", pin, tmp_path)
    assert path.read_bytes() == b"hello train" and not (tmp_path / "wiki.test.raw").exists()
    with pytest.raises(gw.GetError):
        gw.keep(data + b"x", "wiki.train.raw", pin, tmp_path / "other")
    bad = dict(pin, files={**pin["files"], "wiki.train.raw": "0" * 64})
    with pytest.raises(gw.GetError):
        gw.keep(data, "wiki.train.raw", bad, tmp_path / "third")


# ---- the commands -----------------------------------------------------------------------------------------------

LEARNER = '''"""A learner's methods.py: the two GPTQ lines and the scaling line filled in (SIGN and SCALE vary in tests)."""
import numpy as np
from quantkit.ref.granularity import quantize_groups

SIGN = {sign}


def rtn(w, group_size=128):
    return quantize_groups(w, 4, group_size, full_range=True)[0]


def gptq(w, x, group_size=128, damp=0.01, step=None):
    w = np.array(w, dtype=np.float32)
    n = w.shape[1]
    h = 2 * x.astype(np.float64).T @ x.astype(np.float64) / len(x)
    h += damp * np.diag(h).mean() * np.eye(n)
    u = np.linalg.cholesky(np.linalg.inv(h)).T
    q = np.zeros_like(w)
    for j in range(n):
        if step is not None:
            scale = np.float32(step)
        elif j % group_size == 0:
            scale = np.abs(w[:, j:j + group_size]).max(axis=1) / 7.5
            scale[scale == 0] = 1.0
        q[:, j] = np.clip(np.round(w[:, j] / scale), -8, 7) * scale
        err = (w[:, j] - q[:, j]) / u[j, j]
        w[:, j:] -= SIGN * np.outer(err, u[j, j:])
    return q


def apply_scale(w, x, s):
    return {scaled}


def awq(w, x, group_size=128, grid=20):
    y = x @ w.T
    mean = np.maximum(np.abs(x).mean(axis=0), 1e-5)
    best = None
    for k in range(grid):
        s = mean ** (k / grid)
        s = s / np.sqrt(s.max() * s.min())
        ws, xs = apply_scale(w, x, s)
        error = np.mean((xs @ rtn(ws, group_size).T - y) ** 2)
        if best is None or error < best[0]:
            best = (error, k / grid, s)
    _, alpha, s = best
    return rtn(apply_scale(w, x, s)[0], group_size) / s, alpha, s
'''


def _learner(tmp_path, sign=1, scaled="w * s, x / s", name="methods.py"):
    path = tmp_path / name
    path.write_text(LEARNER.replace("{sign}", str(sign)).replace("{scaled}", scaled))
    return path


def _layer_file(path, rows=700, inp=256, out=16, seed=11):
    """A layer file shaped like setup's: invoice-like inputs share a few strong directions, wiki-like inputs do not."""
    rng = np.random.default_rng(seed)
    basis = rng.normal(size=(6, inp)).astype(np.float32)
    big = np.ones(inp, dtype=np.float32); big[[5, 70]] = 20

    def invoice(n):
        return ((rng.normal(size=(n, 6)).astype(np.float32) @ basis) + 0.2 * rng.normal(size=(n, inp)).astype(np.float32)) * big

    def wiki(n):
        return rng.normal(size=(n, inp)).astype(np.float32) * big
    w = (rng.normal(size=(out, inp)) * 0.1).astype(np.float32)
    meta = json.dumps({"layer": "model.layers.12.self_attn.q_proj", "revision": "abc"})
    np.savez(path, W=w, x_invoice=invoice(rows), x_wiki=wiki(rows), x_tuning_invoice=invoice(300),
             x_tuning_wiki=wiki(rows), meta=np.array(meta))
    return path


@pytest.fixture
def in_m9(labs_root, monkeypatch):
    (labs_root / "m9").mkdir()
    monkeypatch.chdir(labs_root)
    assert main(["manifest", "init", "--module", "m9", "--model", "classifier", "--data", "invoices",
                 "--runtime", "numpy", "--device-class", "cpu", "--threads", "4", "--device-id", "test"]) == 0
    return labs_root


def _results(root):
    path = root / "m9" / "work" / "results.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []


def _latest(rows, precision, metric, slice_):
    hits = [r for r in rows if r["artifact"]["precision"] == precision and r["metric"] == metric
            and r["slice"] == slice_]
    return hits[-1]["value"]


# ---- qk ref two-input --------------------------------------------------------------------------------------------

def test_ref_two_input_prints_the_example_and_records_it(in_m9, capsys):
    assert main(["ref", "two-input", "--module", "m9"]) == 0
    out = capsys.readouterr().out
    assert "corr(x1, x2) = 0.995" in out
    assert re.search(r"RTN\s+weights \[0\. 0\.\]\s+output MSE 0\.6530 \(output variance 0\.6529\)", out)
    assert "column 0: rounded to 0, error +0.400; remaining weights now [0.    0.796]" in out
    assert re.search(r"column 1: rounded to 1, error -0\.204; remaining weights now \[0\. 1\.\]", out)
    assert re.search(r"GPTQ\s+weights \[0\. 1\.\]\s+output MSE 0\.0445", out)
    rows = _results(in_m9)
    assert {(r["artifact"]["name"], r["artifact"]["precision"], r["metric"], r["evidence"]) for r in rows} == {
        ("two-input", p, m, "simulated") for p in ("w4-rtn", "w4-gptq") for m in ("weight_mse", "output_mse")}
    assert round(_latest(rows, "w4-gptq", "output_mse", None), 4) == 0.0445


def test_ref_two_input_with_a_correct_learner_file_agrees(in_m9, tmp_path, capsys):
    assert main(["ref", "two-input", "--impl", str(_learner(tmp_path)), "--module", "m9"]) == 0
    assert "your gptq gives the reference's weights" in capsys.readouterr().out


def test_ref_two_input_with_the_sign_of_the_update_flipped_exits_1_and_names_the_column(in_m9, tmp_path, capsys):
    assert main(["ref", "two-input", "--impl", str(_learner(tmp_path, sign=-1)), "--module", "m9"]) == 1
    out = capsys.readouterr().out
    assert "column 1" in out and "does not give the reference's weights" in out


def test_ref_two_input_reports_an_unfinished_learner_file_as_a_setup_problem(in_m9, tmp_path, capsys):
    path = tmp_path / "methods.py"
    path.write_text("def gptq(w, x, **k):\n    raise NotImplementedError('write the update')\n")
    assert main(["ref", "two-input", "--impl", str(path)]) == 2
    assert "write the update" in capsys.readouterr().err


# ---- qk ref methods ----------------------------------------------------------------------------------------------

def test_ref_methods_prints_a_row_per_method_and_records_three_methods(in_m9, tmp_path, capsys):
    layer = _layer_file(tmp_path / "layer-acts.npz")
    assert main(["ref", "methods", str(layer), "--fit", "invoice", "--module", "m9"]) == 0
    out = capsys.readouterr().out
    assert re.search(r"float check: largest difference [0-9.e+-]+, relative [0-9.e+-]+: the rescaled layer is the same layer", out)
    for method in ("rtn", "gptq", "awq"):
        assert re.search(rf"^\s*{method}\s", out, re.M)
    assert "toy mechanism on one layer: evidence simulated" in out
    rows = _results(in_m9)
    assert {r["artifact"]["name"] for r in rows} == {"layer12.q_proj"}
    assert {r["artifact"]["precision"] for r in rows} == {"w4-rtn", "w4-gptq", "w4-awq"}
    assert {r["evidence"] for r in rows} == {"simulated"}
    slices = {r["slice"] for r in rows}
    assert slices == {"fit:invoice", "fit:invoice/output:fit", "fit:invoice/output:tuning-invoice",
                      "fit:invoice/output:tuning-wiki"}
    assert all(r["artifact"]["sha256"] == hashlib.sha256(layer.read_bytes()).hexdigest() for r in rows)
    assert all("group 128, codes -8..7, scale max/7.5, float32 rounding" in r["note"] for r in rows)
    tuning = "fit:invoice/output:tuning-invoice"
    assert _latest(rows, "w4-gptq", "sqnr_db", tuning) > _latest(rows, "w4-rtn", "sqnr_db", tuning) + 3
    assert _latest(rows, "w4-gptq", "weight_mse", "fit:invoice") > _latest(rows, "w4-rtn", "weight_mse", "fit:invoice")
    wiki = "fit:invoice/output:tuning-wiki"
    assert _latest(rows, "w4-gptq", "sqnr_db", wiki) < _latest(rows, "w4-rtn", "sqnr_db", wiki)


def test_ref_methods_does_not_record_the_time_a_fit_took(in_m9, tmp_path):
    layer = _layer_file(tmp_path / "layer-acts.npz")
    assert main(["ref", "methods", str(layer), "--fit", "wiki", "--module", "m9"]) == 0
    assert not any("second" in (r["unit"] or "") or "ms" == r["unit"] for r in _results(in_m9))


def test_ref_methods_with_a_correct_learner_file_matches_the_reference_records(in_m9, tmp_path, capsys):
    layer = _layer_file(tmp_path / "layer-acts.npz")
    assert main(["ref", "methods", str(layer), "--fit", "invoice", "--module", "m9"]) == 0
    reference = _results(in_m9)
    (in_m9 / "m9" / "work" / "results.jsonl").unlink()
    assert main(["ref", "methods", str(layer), "--fit", "invoice", "--impl", str(_learner(tmp_path)),
                 "--module", "m9"]) == 0
    assert "your gptq agrees with the reference" in capsys.readouterr().out
    for r in reference:
        mine = _latest(_results(in_m9), r["artifact"]["precision"], r["metric"], r["slice"])
        assert mine == pytest.approx(r["value"], rel=1e-3)


def test_ref_methods_with_the_broken_scaling_exits_1_with_the_message_and_records_no_awq(in_m9, tmp_path, capsys):
    layer = _layer_file(tmp_path / "layer-acts.npz")
    broken = _learner(tmp_path, scaled="w * s, x", name="broken.py")
    assert main(["ref", "methods", str(layer), "--fit", "invoice", "--methods", "awq", "--impl", str(broken),
                 "--module", "m9"]) == 1
    out = capsys.readouterr().out
    assert "float check failed: (x/s)(w*s)^T differs from x w^T by" in out
    assert "Divide the input by s when you multiply the weight by s." in out
    assert not any(r["artifact"]["precision"] == "w4-awq" for r in _results(in_m9))


def test_ref_methods_with_a_wrong_gptq_exits_1_and_records_no_gptq(in_m9, tmp_path, capsys):
    layer = _layer_file(tmp_path / "layer-acts.npz")
    assert main(["ref", "methods", str(layer), "--fit", "invoice", "--impl", str(_learner(tmp_path, sign=-1)),
                 "--module", "m9"]) == 1
    assert "does not agree with the reference" in capsys.readouterr().out
    assert not any(r["artifact"]["precision"] == "w4-gptq" for r in _results(in_m9))


def test_ref_methods_names_a_missing_array_and_exits_2(in_m9, tmp_path, capsys):
    layer = _layer_file(tmp_path / "layer-acts.npz")
    with np.load(layer) as a:
        np.savez(tmp_path / "cut.npz", **{k: a[k] for k in a.files if k != "x_tuning_wiki"})
    assert main(["ref", "methods", str(tmp_path / "cut.npz"), "--fit", "invoice", "--module", "m9"]) == 2
    assert "x_tuning_wiki" in capsys.readouterr().err


def test_ref_methods_rtn_records_do_not_depend_on_the_fit_set_except_the_fit_slice(in_m9, tmp_path):
    layer = _layer_file(tmp_path / "layer-acts.npz")
    for fit in ("invoice", "wiki"):
        assert main(["ref", "methods", str(layer), "--fit", fit, "--methods", "rtn", "--module", "m9"]) == 0
    rows = _results(in_m9)
    for tail in ("tuning-invoice", "tuning-wiki"):
        assert _latest(rows, "w4-rtn", "sqnr_db", f"fit:invoice/output:{tail}") == _latest(
            rows, "w4-rtn", "sqnr_db", f"fit:wiki/output:{tail}")
    assert _latest(rows, "w4-rtn", "weight_mse", "fit:invoice") == _latest(rows, "w4-rtn", "weight_mse", "fit:wiki")


# ---- qk ref smooth -----------------------------------------------------------------------------------------------

def test_ref_smooth_prints_ratios_and_records_w8a8_with_and_without_smoothing(in_m9, tmp_path, capsys):
    layer = _layer_file(tmp_path / "layer-acts.npz")
    assert main(["ref", "smooth", str(layer), "--alpha", "0.5", "--module", "m9"]) == 0
    out = capsys.readouterr().out
    ratios = [float(v) for v in re.findall(r"act ratio largest/median\s+([0-9.]+)", out)]
    assert len(ratios) == 2 and ratios[1] < ratios[0] / 2
    assert "float check" in out and "no smoothing" in out
    rows = _results(in_m9)
    assert {(r["artifact"]["precision"], r["slice"]) for r in rows} == {("w8a8", None), ("w8a8-smooth", "alpha:0.5")}
    assert _latest(rows, "w8a8-smooth", "sqnr_db", "alpha:0.5") > _latest(rows, "w8a8", "sqnr_db", None)
    assert all(r["evidence"] == "simulated" and "activation ratio" in r["note"] for r in rows)


def test_ref_smooth_takes_several_alphas_and_the_ratio_falls_as_alpha_rises(in_m9, tmp_path, capsys):
    layer = _layer_file(tmp_path / "layer-acts.npz")
    assert main(["ref", "smooth", str(layer), "--alpha", "0.3", "0.5", "0.8", "--module", "m9"]) == 0
    out = capsys.readouterr().out
    ratios = [float(v) for v in re.findall(r"smoothing alpha=\S+: act ratio largest/median\s+([0-9.]+)", out)]
    assert len(ratios) == 3 and ratios[0] > ratios[1] > ratios[2]
    assert {r["slice"] for r in _results(in_m9)} == {None, "alpha:0.3", "alpha:0.5", "alpha:0.8"}


def test_ref_smooth_refuses_an_alpha_above_one(in_m9, tmp_path, capsys):
    layer = _layer_file(tmp_path / "layer-acts.npz")
    assert main(["ref", "smooth", str(layer), "--alpha", "1.5", "--module", "m9"]) == 2
    assert "alpha" in capsys.readouterr().err


# ---- qk compare --layer and --records ------------------------------------------------------------------------------

def _measure_all(root, tmp_path, fits=("invoice", "wiki")):
    layer = _layer_file(tmp_path / "layer-acts.npz")
    for fit in fits:
        assert main(["ref", "methods", str(layer), "--fit", fit, "--module", "m9"]) == 0
    return layer


def test_compare_layer_joins_three_methods_and_two_fits_into_comparison_json(in_m9, tmp_path, capsys):
    _measure_all(in_m9, tmp_path)
    capsys.readouterr()
    assert main(["compare", "--layer", "layer12.q_proj", "--module", "m9"]) == 0
    out = capsys.readouterr().out
    for word in ("w4-rtn", "w4-gptq", "w4-awq", "invoice", "wiki", "simulated"):
        assert word in out
    comparison = json.loads((in_m9 / "m9" / "work" / "report" / "comparison.json").read_text())
    assert comparison["schema"] == "comparison/1" and comparison["baseline"] == "w4-rtn"
    rows = comparison["rows"]
    assert {r["evidence"] for r in rows} == {"simulated"}
    for tail in ("output:fit", "output:tuning-invoice", "output:tuning-wiki"):
        found = [r for r in rows if r["slice"].endswith(tail)]
        assert len(found) == 6 and {(r["precision"], r["slice"].split("/")[0]) for r in found} == {
            (p, f"fit:{f}") for p in ("w4-rtn", "w4-gptq", "w4-awq") for f in ("invoice", "wiki")}
    gptq = next(r for r in rows if r["precision"] == "w4-gptq" and r["slice"] == "fit:invoice/output:tuning-invoice")
    rtn = next(r for r in rows if r["precision"] == "w4-rtn" and r["slice"] == "fit:invoice/output:tuning-invoice")
    assert gptq["delta_vs_baseline"] == pytest.approx(gptq["value"] - rtn["value"]) and rtn["delta_vs_baseline"] == 0


def test_compare_layer_does_not_pull_in_a_measured_record_of_another_artifact(in_m9, tmp_path, capsys):
    from quantkit.results import append_record, make_record
    _measure_all(in_m9, tmp_path)
    digest = hashlib.sha256((in_m9 / "m9" / "work" / "manifest.json").read_bytes()).hexdigest()
    append_record(in_m9 / "m9" / "work" / "results.jsonl",
                  make_record(digest, "llm-q4_k_m.gguf", "q4_k_m", "file_bytes", 397813280, "bytes"))
    assert main(["compare", "--layer", "layer12.q_proj", "--module", "m9"]) == 0
    rows = json.loads((in_m9 / "m9" / "work" / "report" / "comparison.json").read_text())["rows"]
    assert {r["artifact"] for r in rows} == {"layer12.q_proj"}


def test_compare_layer_refuses_to_mix_simulated_and_measured_rows_of_one_artifact(in_m9, tmp_path, capsys):
    from quantkit.results import append_record, make_record
    _measure_all(in_m9, tmp_path)
    digest = hashlib.sha256((in_m9 / "m9" / "work" / "manifest.json").read_bytes()).hexdigest()
    append_record(in_m9 / "m9" / "work" / "results.jsonl",
                  make_record(digest, "layer12.q_proj", "w4-gptq", "sqnr_db", 30.0, "dB",
                              slice="fit:invoice/output:tuning-invoice", evidence="measured"))
    assert main(["compare", "--layer", "layer12.q_proj", "--module", "m9"]) == 2
    err = capsys.readouterr().err
    assert "simulated" in err and "measured" in err


def test_compare_layer_without_records_exits_2(in_m9, capsys):
    assert main(["compare", "--layer", "layer12.q_proj", "--module", "m9"]) == 2


def test_compare_still_needs_a_baseline_and_a_candidate_without_layer(in_m9, capsys):
    assert main(["compare", "--module", "m9"]) == 2


def _supplied(folder, tamper=False):
    from quantkit.results import make_record
    folder.mkdir()
    manifest = folder / "manifest.json"
    manifest.write_text(json.dumps({"device": "a CUDA GPU", "driver": "x"}))
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    rows = [make_record(digest, "gpu-gptq", p, "perplexity", v, "ppl", evidence="supplied-trace")
            for p, v in (("w4-rtn", 19.0), ("w4-gptq", 18.5))]
    (folder / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    if tamper:
        manifest.write_text(json.dumps({"device": "another machine"}))
    return folder / "results.jsonl"


def test_compare_records_keeps_the_supplied_trace_evidence(in_m9, tmp_path, capsys):
    records = _supplied(tmp_path / "gpu")
    assert main(["compare", "--records", str(records), "--module", "m9"]) == 0
    assert "supplied-trace" in capsys.readouterr().out
    rows = json.loads((in_m9 / "m9" / "work" / "report" / "comparison-supplied.json").read_text())["rows"]
    assert {r["evidence"] for r in rows} == {"supplied-trace"} and len(rows) == 2


def test_compare_records_exits_2_when_the_manifest_hash_does_not_match(in_m9, tmp_path, capsys):
    records = _supplied(tmp_path / "gpu", tamper=True)
    assert main(["compare", "--records", str(records), "--module", "m9"]) == 2
    assert "manifest" in capsys.readouterr().err


# ---- qk measure size on safetensors ---------------------------------------------------------------------------------

def _safetensors(path, tensors):
    """Write a .safetensors file: 8-byte header length, JSON header, then the bytes. tensors: name -> (dtype, shape)."""
    widths = {"F32": 4, "F16": 2, "I32": 4, "I64": 8}
    header, offset = {}, 0
    for name, (dtype, shape) in tensors.items():
        size = int(np.prod(shape)) * widths[dtype]
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + size]}
        offset += size
    blob = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(blob)) + blob + bytes(offset))
    return path


TENSORS = {"model.embed_tokens.weight": ("F32", (4, 3)),
           "model.layers.0.mlp.down_proj.weight_packed": ("I32", (2, 2)),
           "model.layers.0.mlp.down_proj.weight_scale": ("F32", (2, 1)),
           "model.layers.0.mlp.down_proj.weight_shape": ("I64", (2,)),
           "model.norm.weight": ("F32", (3,))}


def test_measure_size_reads_a_safetensors_header_and_prints_bytes_by_dtype_and_role(in_m9, tmp_path, capsys):
    folder = tmp_path / "ckpt"; folder.mkdir()
    _safetensors(folder / "model.safetensors", TENSORS)
    total = (folder / "model.safetensors").stat().st_size
    assert main(["measure", "size", str(folder), "--module", "m9", "--precision", "w4-gptq", "--by-dtype"]) == 0
    out = capsys.readouterr().out
    assert f"file_bytes {total}" in out
    assert re.search(r"F32\s+3 tensors\s+17 values\s+68 bytes", out) and re.search(r"I32\s+1 tensors\s+4 values\s+16 bytes", out)
    assert re.search(r"embedding\s+1 tensors\s+12 values\s+48 bytes", out) and re.search(r"packed codes\s+1 tensors\s+4 values\s+16 bytes", out)
    assert re.search(r"scales\s+1 tensors\s+2 values\s+8 bytes", out) and re.search(r"the rest\s+2 tensors\s+5 values\s+28 bytes", out)
    row = _results(in_m9)[-1]
    assert row["metric"] == "file_bytes" and row["value"] == total and row["artifact"]["precision"] == "w4-gptq"


def test_measure_size_sums_every_safetensors_file_of_a_folder_and_takes_one_file_too(in_m9, tmp_path, capsys):
    folder = tmp_path / "ckpt"; folder.mkdir()
    a = _safetensors(folder / "model-1.safetensors", {"a.weight": ("F16", (8,))})
    b = _safetensors(folder / "model-2.safetensors", {"b.weight": ("F16", (4,))})
    assert main(["measure", "size", str(folder), "--module", "m9", "--precision", "w4-gptq"]) == 0
    assert f"file_bytes {a.stat().st_size + b.stat().st_size}" in capsys.readouterr().out
    assert main(["measure", "size", str(a), "--module", "m9", "--precision", "w4-gptq"]) == 0
    assert f"file_bytes {a.stat().st_size}" in capsys.readouterr().out


def test_measure_size_of_a_folder_without_safetensors_exits_2(in_m9, tmp_path, capsys):
    (tmp_path / "empty").mkdir()
    assert main(["measure", "size", str(tmp_path / "empty"), "--module", "m9", "--precision", "w4-gptq"]) == 2


def test_measure_size_still_reads_an_onnx_file(in_m9, tiny_onnx, capsys):
    assert main(["measure", "size", str(tiny_onnx), "--module", "m9", "--precision", "fp32", "--by-dtype"]) == 0
    assert "FLOAT" in capsys.readouterr().out


# ---- predictions, precision labels and qk check m9 ---------------------------------------------------------------

def test_the_m9_steps_exist_two_required_and_two_optional():
    from quantkit.predictions import STEPS, steps_for
    assert set(steps_for("m9")) == {"m9-weight-error", "m9-wiki-calibration"}
    assert STEPS["m9-smooth-alpha"]["optional"] and STEPS["m9-whole-vs-q4"]["optional"]
    assert "smallest weight error" in STEPS["m9-weight-error"]["question"]
    assert "wiki text" in STEPS["m9-wiki-calibration"]["question"]
    assert "89" in STEPS["m9-whole-vs-q4"]["question"] and "96" in STEPS["m9-whole-vs-q4"]["question"]


def test_the_new_precision_labels_are_known():
    assert {"w4-rtn", "w4-gptq", "w4-awq", "w8a8", "w8a8-smooth"} <= set(PRECISIONS)


NOTE = """# Method note
## Question
Which 4-bit method for the server build?
## Layer and data
Layer 12 q_proj, invoice and wiki text.
## Results
GPTQ 31 dB on held-out invoice prompts.
## Calibration
GPTQ fitted on wiki text fell to RTN's level.
## Recommendation
GPTQ calibrated on invoice text, confirmed on the whole model.
"""


@pytest.fixture
def full_m9(in_m9, tmp_path):
    assert main(["ref", "two-input", "--module", "m9"]) == 0
    _measure_all(in_m9, tmp_path)
    layer = tmp_path / "layer-acts.npz"
    assert main(["ref", "smooth", str(layer), "--alpha", "0.5", "--module", "m9"]) == 0
    assert main(["compare", "--layer", "layer12.q_proj", "--module", "m9"]) == 0
    report = in_m9 / "m9" / "work" / "report"
    (report / "method-note.md").write_text(NOTE)
    for step, answer, observed in (("m9-weight-error", "RTN smallest weight error", "RTN; GPTQ best output"),
                                   ("m9-wiki-calibration", "still beats RTN", "about RTN's level")):
        assert main(["predict", step, "--answer", answer]) == 0
        assert main(["predict", step, "--observed", observed]) == 0
    return in_m9


def test_check_m9_passes_with_everything_in_place(full_m9, capsys):
    capsys.readouterr()
    assert main(["check", "m9"]) == 0
    assert "PASS" in capsys.readouterr().out


def test_check_m9_wants_both_predictions(full_m9, capsys):
    path = full_m9 / "m9" / "work" / "predictions.jsonl"
    lines = [l for l in path.read_text().splitlines() if "m9-wiki-calibration" not in l]
    path.write_text("\n".join(lines) + "\n")
    assert main(["check", "m9"]) == 1
    assert "m9-wiki-calibration" in capsys.readouterr().out


def test_check_m9_wants_the_note_with_five_headings_and_a_recommendation(full_m9, capsys):
    note = full_m9 / "m9" / "work" / "report" / "method-note.md"
    note.write_text(NOTE.replace("GPTQ calibrated on invoice text, confirmed on the whole model.", ""))
    assert main(["check", "m9"]) == 1
    assert "Recommendation" in capsys.readouterr().out
    note.write_text(NOTE.replace("## Calibration", "## Something else"))
    assert main(["check", "m9"]) == 1
    assert "Calibration" in capsys.readouterr().out


@pytest.mark.parametrize("precision", ["w4-rtn", "w4-gptq", "w4-awq"])
def test_check_m9_wants_each_method_measured_for_both_fits(full_m9, capsys, precision):
    path = full_m9 / "m9" / "work" / "results.jsonl"
    keep = [l for l in path.read_text().splitlines()
            if not (f'"precision": "{precision}"' in l and "fit:wiki" in l and "layer12" in l)]
    path.write_text("\n".join(keep) + "\n")
    assert main(["check", "m9"]) == 1
    assert precision in capsys.readouterr().out


def test_check_m9_wants_the_two_input_and_smoothing_records_and_the_comparison(full_m9, capsys):
    path = full_m9 / "m9" / "work" / "results.jsonl"
    original = path.read_text()
    path.write_text("\n".join(l for l in original.splitlines() if "two-input" not in l) + "\n")
    assert main(["check", "m9"]) == 1 and "two-input" in capsys.readouterr().out
    path.write_text("\n".join(l for l in original.splitlines() if "w8a8" not in l) + "\n")
    assert main(["check", "m9"]) == 1 and "w8a8" in capsys.readouterr().out
    path.write_text(original)
    (full_m9 / "m9" / "work" / "report" / "comparison.json").unlink()
    assert main(["check", "m9"]) == 1 and "comparison.json" in capsys.readouterr().out


def test_check_m9_accepts_simulated_records_after_the_manifest_is_rewritten(full_m9, capsys):
    # optional 2 rewrites the manifest for llama.cpp; the layer records measure arrays, not a runtime
    assert main(["manifest", "init", "--module", "m9", "--model", "classifier", "--data", "invoices",
                 "--runtime", "numpy", "--device-class", "cpu", "--threads", "2", "--device-id", "test"]) == 0
    capsys.readouterr()
    assert main(["check", "m9"]) == 0
    assert "PASS" in capsys.readouterr().out


def test_compare_of_files_keeps_the_layer_comparison_in_m9(full_m9):
    work = full_m9 / "m9" / "work"
    before = (work / "report" / "comparison.json").read_text()
    from quantkit.cli import _comparison_name
    assert _comparison_name("m9", files=True) == "comparison-files.json"
    assert _comparison_name("m9", files=False) == "comparison.json"
    assert _comparison_name("m8", files=True) == "comparison.json"
    assert (work / "report" / "comparison.json").read_text() == before
