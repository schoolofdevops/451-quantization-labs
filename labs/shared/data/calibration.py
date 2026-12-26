"""Seeded text for calibrating and tuning a quantizer.

Four sets, all drawn the same way every time:

  invoice calibration   seed 9001  128 invoice messages with the gold answer, in the model's chat format (in-domain)
  wiki calibration      seed 9002  128 chunks of 200 words from the WikiText-2 train text (generic)
  invoice tuning        seed 9003  24 invoice prompts without the answer (held out)
  wiki tuning           seed 9004  128 chunks of 200 words, a different draw (held out)

The invoice messages come from the same six templates as the course's 24 test messages (shared/data/invoices.jsonl)
but never repeat one: the tests in labs/tests/test_m9_kit.py check that no calibration or tuning message is a test
message. Only the quality commands read the test messages.
"""

import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
SYSTEM = ("Extract four fields from the message and reply with one JSON object and nothing else. "
          'Keys: "invoice" (the invoice id), "amount" (number, no currency sign, no thousands separator), '
          '"currency" (ISO 4217 code), "due_date" (YYYY-MM-DD).')
SEEDS = {"invoice": 9001, "wiki": 9002, "tuning_invoice": 9003, "tuning_wiki": 9004}

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]
CURRENCIES = {"EUR": ("EUR", "€"), "USD": ("USD", "$"), "GBP": ("GBP", "£"), "INR": ("INR", "Rs ")}
TEMPLATES = ["Invoice {inv} for {amt} is due on {date}.", "Please pay {amt} against {inv} by {date}.",
             "Reminder: {inv}, total {amt}, payment deadline {date}.",
             "We have issued {inv} to your account. The balance of {amt} falls due {date}.",
             "Re: {inv} - amount outstanding {amt}; settle before {date}.",
             "Your statement lists {inv} at {amt}, payable no later than {date}."]


def _date(y, m, d, style):
    return [f"{d} {MONTHS[m - 1]} {y}", f"{MONTHS[m - 1]} {d}, {y}", f"{y}-{m:02d}-{d:02d}",
            f"{d:02d}/{m:02d}/{y}"][style]


def chat(text):
    """One user message in the Qwen chat format, with the system message and an open assistant turn."""
    return f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"


def invoice_set(n, seed, with_answer=True):
    """`n` invoice prompts from `seed`. With the answer each ends with the gold JSON and `<|im_end|>`."""
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        inv = f"INV-{rng.randint(1000, 9999)}"
        code = rng.choice(list(CURRENCIES))
        sym = CURRENCIES[code][1] if i % 2 == 0 else CURRENCIES[code][0] + " "
        cents = rng.choice([0, 0, 50, 75, 99])
        whole = rng.choice([85, 240, 1250, 3480, 12900, 56000])
        shown = f"{whole:,}" + (f".{cents:02d}" if cents or i % 3 == 0 else "")
        y, m, d = 2026, rng.randint(1, 12), rng.randint(1, 28)
        style = i % 4
        text = TEMPLATES[i % 6].format(inv=inv, amt=f"{sym}{shown}".replace("  ", " "), date=_date(y, m, d, style))
        if style == 3:
            text += " Dates are written day first."
        prompt = chat(text)
        if with_answer:
            answer = json.dumps({"invoice": inv, "amount": float(f"{whole}.{cents:02d}"), "currency": code,
                                 "due_date": f"{y}-{m:02d}-{d:02d}"})
            prompt += f"{answer}<|im_end|>"
        rows.append(prompt)
    return rows


def wiki_set(text, n, seed, words=200):
    """`n` chunks of `words` consecutive words of `text`, starting at seeded positions."""
    tokens = text.split()
    rng = random.Random(seed)
    return [" ".join(tokens[s:s + words]) for s in (rng.randrange(0, len(tokens) - words) for _ in range(n))]
