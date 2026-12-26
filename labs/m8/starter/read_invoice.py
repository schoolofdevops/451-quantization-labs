"""Read one reply the way the back-office application does.

Usage (from the labs folder):  uv run python m8/starter/read_invoice.py <replies.jsonl> <id>

A replies file holds one JSON record per line: {"id": ..., "reply": "<the model's text>", ...}.
The application looks the record up, takes the JSON object out of the reply and prints one line.
"""

import json
import re
import sys


def find_record(path, record_id):
    with open(path) as f:
        for line in f:
            record = json.loads(line)
            if record["id"] == record_id:
                return record
    sys.exit(f"read_invoice: no record with id {record_id} in {path}")


def parse(text):
    """The first JSON object in the reply, with a Markdown code fence removed."""
    text = re.sub(r"^```[a-z]*\n|\n```\s*$", "", text.strip())
    start = text.index("{")
    return json.JSONDecoder().raw_decode(text[start:])[0]


def describe(reply):
    """Name the top-level keys; an object value is shown with its own keys."""
    parts = []
    for key, value in reply.items():
        if isinstance(value, dict):
            parts.append(f"{key} (an object with {', '.join(value)})")
        else:
            parts.append(key)
    return ", ".join(parts)


def main():
    path, record_id = sys.argv[1], int(sys.argv[2])
    reply = parse(find_record(path, record_id)["reply"])

    # TODO: read reply["invoice"], reply["amount"], reply["currency"] and reply["due_date"],
    # then print them as:  INV-9062  240.75 EUR  due 2026-03-13
    sys.exit("read_invoice: the TODO block is not filled in yet")


if __name__ == "__main__":
    main()
