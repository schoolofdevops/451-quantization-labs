"""Long-context retrieval: one early fact in a long passage, asked at the end.

Each prompt is a passage of about `tokens` tokens from a text file, one sentence with a random code placed after the
first tenth of it, and a question for the code. The answer is found only when the whole code is in the reply.
"""

import json
import random
import statistics
import time
import urllib.error
import urllib.request

from quantkit.measure.llama import serve
from quantkit.pins import KitError
from quantkit.trace import latency_stats

QUESTION = "Question: What is the access code for the archive room? Reply with the code only."
NEEDLE = "Note: the access code for the archive room is {code}."
DEPTH = 0.10
MARGIN = 1.2
LETTERS = "KRTMXZ"
MAX_TOKENS = 24


def context_for(prompt_tokens):
    """The prompt plus 20%, rounded up to whole blocks of 256 cells (the margin the research needed)."""
    return -(-int(prompt_tokens * MARGIN) // 256) * 256


def found(code, answer):
    """True only when the whole code is in the answer."""
    return code in answer


def needle_found(path):
    """{"found", "of"} for a replies file of `{"code", "reply"}` lines (replies made elsewhere), None when it is missing."""
    import json
    from pathlib import Path
    if not Path(path).is_file():
        return None
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    return {"found": sum(1 for r in rows if r.get("code") and r["code"] in (r.get("reply") or "")), "of": len(rows)}


def build_prompts(text, tokens, count, seed, count_tokens):
    """[{"code", "prompt", "tokens"}] : `count` prompts of at least `tokens` tokens, the same for the same seed."""
    lines = [l for l in text.split("\n") if l.strip()]
    if len(lines) < 10:
        raise KitError("the text has too few lines to build a passage from")
    rng = random.Random(seed)
    prompts = []
    for _ in range(count):
        code = f"{rng.randint(1000, 9999)}-{rng.choice(LETTERS)}{rng.choice(LETTERS)}"
        start = rng.randrange(len(lines))
        body, used, i = [], 0, start
        while used < tokens:
            line = lines[i % len(lines)]
            body.append(line)
            used += count_tokens(line)
            i += 1
        cut, seen = 0, 0
        for n, line in enumerate(body):
            seen += count_tokens(line)
            if seen >= tokens * DEPTH:
                cut = n + 1
                break
        passage = "\n".join(body[:cut] + [NEEDLE.format(code=code)] + body[cut:])
        prompt = f"Read the text and answer the question.\n\n{passage}\n\n{QUESTION}"
        prompts.append({"code": code, "prompt": prompt, "tokens": count_tokens(prompt)})
    return prompts


def ask(port, prompt, seed, timeout=3600):
    body = {"messages": [{"role": "user", "content": prompt}], "temperature": 0, "seed": seed,
            "max_tokens": MAX_TOKENS, "cache_prompt": False}
    request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)["choices"][0]["message"]["content"].strip()
    except urllib.error.HTTPError as e:
        raise KitError(f"llama-server answered HTTP {e.code}: the prompt did not fit the context")
    except (urllib.error.URLError, OSError, KeyError, IndexError, ValueError) as e:
        raise KitError(f"llama-server did not give a reply ({e})")


def run_needle(weights, pairs, prompts, threads, temperature, seed, startup_timeout=300):
    """{(k, v): {"hits": [bool], "answers": [str], "seconds": [float]}} for each cache pair, one server per pair."""
    context = context_for(max(p["tokens"] for p in prompts))
    out = {}
    for k, v in pairs:
        hits, answers, seconds = [], [], []
        with serve(weights, context, threads, temperature, seed, startup_timeout, slots=1, k_type=k, v_type=v,
                   host="127.0.0.1") as port:
            for p in prompts:
                t0 = time.monotonic()
                answer = ask(port, p["prompt"], seed)
                seconds.append(time.monotonic() - t0)
                answers.append(answer)
                hits.append(found(p["code"], answer))
        out[(k, v)] = {"hits": hits, "answers": answers, "seconds": seconds, "context": context}
    return out
