"""Structured extraction measured on a GGUF file: ask every message, score the replies, keep them, and write the
failure example that `qk compare --failure-example` puts in comparison.json."""

import json
from pathlib import Path

from quantkit.data import invoices
from quantkit.measure.llama import chat, serve
from quantkit.pins import KitError


def ask_all(gguf, messages, decoding, threads, startup_timeout=300, **server_options):
    """[reply text] for each message, from one llama-server that is stopped afterwards, also on an error.

    `server_options` are passed to `serve` (module 11: the cache types)."""
    replies = []
    system = invoices().SYSTEM
    with serve(gguf, decoding["context"], threads, decoding["temperature"], decoding["seed"], startup_timeout,
               **server_options) as port:
        for message in messages:
            try:
                replies.append(chat(port, system, message["text"], decoding["temperature"], decoding["seed"],
                                    decoding["max_tokens"]))
            except KitError as e:
                raise KitError(f"record {message['id']}: {e}")
    return replies


def supplied_replies(path, messages):
    """[reply text] in the order of `messages`, from a raw reply file made elsewhere.

    One JSON line per message with `id` and `reply`; other keys are ignored. Every message needs exactly one reply
    and no reply may name an unknown id."""
    path = Path(path)
    by_id = {}
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            ident, reply = row["id"], row["reply"]
        except (ValueError, KeyError, TypeError):
            raise KitError(f"{path.name} line {number}: each line needs JSON with `id` and `reply`")
        if ident in by_id:
            raise KitError(f"{path.name}: id {ident} appears twice")
        by_id[ident] = reply if isinstance(reply, str) else ""
    wanted = [m["id"] for m in messages]
    unknown = sorted(set(by_id) - set(wanted))
    if unknown:
        raise KitError(f"{path.name}: ids {', '.join(str(i) for i in unknown)} are not messages of this run")
    missing = [i for i in wanted if i not in by_id]
    if missing:
        raise KitError(f"{path.name}: no reply for id {', '.join(str(i) for i in missing)}")
    return [by_id[i] for i in wanted]


def score_all(messages, replies):
    """Records for the reply file: id, text, template, reply, flags, reason, detail, unwrapped."""
    out = []
    for message, reply in zip(messages, replies):
        score = invoices().score_reply(reply, message["gold"])
        out.append({"id": message["id"], "text": message["text"], "template": message.get("template"),
                    "reply": reply, **score})
    return out


def write_replies(path, scored):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in scored))


def read_replies(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def new_failures(scored, baseline):
    """Ids that fail in `scored` and do not fail in the baseline replies."""
    before = {r["id"]: r["reason"] for r in baseline}
    return [r["id"] for r in scored if r["reason"] and before.get(r["id"], "absent") is None]


def why_it_matters(reason, values_right):
    """One sentence on what a failing reply does to the application that reads it."""
    if reason == "nested":
        lead = "every value is right, but" if values_right else "the values sit one level down, and"
        return f"{lead} a parser that reads reply[\"amount\"] finds no key"
    if reason == "missing-key":
        return "a key the application reads is absent or renamed, so reading it fails"
    if reason == "not-json":
        return "the reply does not parse, so the application gets nothing to read"
    return "a value in the reply differs from the message, and nothing in the reply signals it"


def failure_example(work, spec, baseline_name, candidates):
    """The `failure_example` block of comparison.json for `ID:ARTIFACT` (a message id and a compared file's name)."""
    head, sep, name = spec.partition(":")
    if not sep or not head.isdigit() or not name:
        raise KitError(f"--failure-example takes ID:ARTIFACT, for example 3:llm-q5_k_m.gguf (got '{spec}')")
    if name == baseline_name:
        raise KitError("a failure example is a record the baseline gets right and the candidate gets wrong: "
                       "name a candidate, not the baseline")
    if name not in candidates:
        raise KitError(f"{name} is not one of the compared files ({', '.join(candidates)})")
    record = int(head)

    def load(file_name):
        path = Path(work) / "replies" / f"{file_name}.jsonl"        # a name written by --score-replies (module 13)
        if not path.is_file():
            path = Path(work) / "replies" / f"{Path(file_name).stem}.jsonl"
        if not path.is_file():
            raise KitError(f"no replies for {file_name}: run `qk measure extraction` on it first")
        return {r["id"]: r for r in read_replies(path)}

    base, cand = load(baseline_name), load(name)
    if record not in cand:
        raise KitError(f"record {record} is not in the replies of {name}")
    row = cand[record]
    if row["reason"] is None:
        raise KitError(f"record {record} is correct for {name}; pick a failing record")
    if record not in base:
        raise KitError(f"record {record} is not in the replies of {baseline_name}")
    return {"input": row["text"], "baseline_output": base[record]["reply"], "candidate_output": row["reply"],
            "reason": row["reason"],
            "why_it_matters": why_it_matters(row["reason"], bool(row["unwrapped"]) and all(row["unwrapped"].values()))}
