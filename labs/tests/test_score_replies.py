"""`qk measure extraction --score-replies FILE` (kit task K4): score replies made elsewhere, for example by vLLM on a
GPU, with the same scorer the live path uses. No model file and no llama-server are needed."""

import json

import pytest

from quantkit.cli import main
from quantkit.data import invoices
from quantkit.measure.extraction import supplied_replies
from quantkit.pins import KitError

from test_m8_kit import (init_m8, llama_bin, m8_labs, make_gguf, messages_file, records_of, replies_for,  # noqa: F401
                         run_extraction, served)


def raw_file(tmp_path, rows, replies_by_id, name="raw-replies.jsonl", extra=None):
    path = tmp_path / name
    path.write_text("".join(json.dumps({"id": r["id"], "text": r["text"], "reply": replies_by_id[r["id"]], **(extra or {})})
                            + "\n" for r in rows))
    return path


def live_values(root, name):
    return {(r["metric"], r["slice"]): r["value"] for r in records_of(root) if r["artifact"]["name"] == name}


def test_scores_equal_the_live_paths_on_a_recorded_reply_file(served, llama_bin, tmp_path):  # noqa: F811
    code, path, rows = run_extraction(tmp_path, "q5_k_m")
    assert code == 0
    live = {r["id"]: r["reply"] for r in map(json.loads, (served / "m8/work/replies/llm-q5_k_m.jsonl").read_text().splitlines())}
    messages, _ = messages_file(tmp_path)
    raw = raw_file(tmp_path, rows, live, extra={"flags": "ignored"})
    assert main(["measure", "extraction", "--score-replies", str(raw), "--module", "m8", "--precision", "q5_k_m",
                 "--artifact-name", "gpu-q5", "--messages", str(messages)]) == 0
    assert live_values(served, "gpu-q5") == live_values(served, "llm-q5_k_m.gguf")


def test_the_records_name_the_replies_file_and_the_evidence(served, tmp_path):
    messages, rows = messages_file(tmp_path)
    texts = {r["id"]: "{}" for r in rows}
    raw = raw_file(tmp_path, rows, texts)
    assert main(["measure", "extraction", "--score-replies", str(raw), "--module", "m8", "--precision", "q5_k_m",
                 "--messages", str(messages)]) == 0
    got = [r for r in records_of(served) if r["artifact"]["name"] == "raw-replies"]
    assert got and {r["evidence"] for r in got} == {"supplied-trace"} and {r["metric"] for r in got} == {"exact_field"}
    assert all(len(r["artifact"]["sha256"]) == 64 for r in got)
    assert (served / "m8/work/replies/raw-replies.jsonl").is_file()          # the scored copy, for --failure-example


def test_the_evidence_label_can_be_measured(served, tmp_path):
    messages, rows = messages_file(tmp_path)
    raw = raw_file(tmp_path, rows, {r["id"]: "{}" for r in rows})
    main(["measure", "extraction", "--score-replies", str(raw), "--module", "m8", "--precision", "q5_k_m",
          "--messages", str(messages), "--evidence", "measured"])
    assert {r["evidence"] for r in records_of(served)} == {"measured"}


def test_a_reply_file_must_cover_every_message_once(tmp_path):
    messages = [m for m in invoices().load_messages() if m["id"] in (2, 3)]
    path = tmp_path / "r.jsonl"
    path.write_text(json.dumps({"id": 2, "reply": "{}"}) + "\n")
    with pytest.raises(KitError, match="no reply for id 3"):
        supplied_replies(path, messages)
    path.write_text("".join(json.dumps({"id": i, "reply": "{}"}) + "\n" for i in (2, 3, 99)))
    with pytest.raises(KitError, match="99"):
        supplied_replies(path, messages)
    path.write_text("".join(json.dumps({"id": i, "reply": "{}"}) + "\n" for i in (2, 2, 3)))
    with pytest.raises(KitError, match="twice"):
        supplied_replies(path, messages)
    path.write_text('{"id": 2}\n')
    with pytest.raises(KitError, match="id` and `reply"):
        supplied_replies(path, messages)


def test_a_gguf_file_and_the_replies_option_do_not_mix_and_one_is_needed(served, tmp_path, capsys):
    both = ["measure", "extraction", str(tmp_path / "x.gguf"), "--score-replies", str(tmp_path / "r.jsonl"),
            "--module", "m8", "--precision", "q5_k_m"]
    assert main(both) == 2 and "not both" in capsys.readouterr().err
    neither = ["measure", "extraction", "--module", "m8", "--precision", "q5_k_m"]
    assert main(neither) == 2 and "--score-replies" in capsys.readouterr().err


def test_the_default_live_command_line_is_unchanged(capsys):
    with pytest.raises(SystemExit):
        main(["measure", "extraction", "--help"])
    out = capsys.readouterr().out
    assert "artifact" in out and "--cache" in out and "--score-replies" in out
