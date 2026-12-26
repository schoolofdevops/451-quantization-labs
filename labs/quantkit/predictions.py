"""Predictions: one JSON object per line of predictions.jsonl.

A lab step that asks for a prediction stores it before the result exists. The answer can be changed
until the result is recorded; after that it is fixed. A wrong prediction is never a failure.
"""

import json
import re
from pathlib import Path

from quantkit.pins import KitError

# Every predict-then-run step of the course. The step id starts with its module.
STEPS = {
    "m2-collide": {
        "module": "m2",
        "question": "At 4 bits with scale 0.27, which values in row 0 of W share a code?",
    },
    "m3-wrap": {
        "module": "m3",
        "question": "Input code 109 minus zero point -128, both kept as INT8: what does NumPy print?",
    },
    "m4-metadata": {
        "module": "m4",
        "question": "32 weights at 4 bits, with one FP32 scale for every weight: how many bytes are stored in total?",
    },
    "m5-narrow-range": {
        "module": "m5",
        "question": "The calibration images come from a darker camera (every pixel at half brightness). "
                    "How far does overall accuracy fall, and which class falls most?",
    },
    "m5-narrow-class": {
        "module": "m5",
        "optional": True,
        "question": "You calibrate on footwear only (sandal, sneaker, ankle-boot). Which class gets worse, "
                    "and how far does overall accuracy move?",
    },
    "m6-encoder-topk": {
        "module": "m6",
        "question": "The INT8 encoder's query embeddings point the same way as the FP32 ones (cosine about 0.97). "
                    "Of 60 queries, how many keep an identical top-5 list, and how far does Recall@5 move?",
    },
    "m6-seq-speed": {
        "module": "m6",
        "question": "Is the INT8 encoder faster than the FP32 encoder on 8 tokens, and on 128 tokens?",
    },
    "m7-first-divergent": {
        "module": "m7",
        "question": "Which tensor is the first to go wrong: the image going in, a convolution, or the last Gemm? Name it.",
    },
    "m7-one-layer": {
        "module": "m7",
        "question": "Leave the first divergent layer in float and keep the dark calibration set. "
                    "Does every class come back within 2 points of float?",
    },
    "m8-q4-bytes": {
        "module": "m8",
        "question": "The checkpoint has 494,032,768 weights and the recipe is called Q4_K_M. "
                    "How many bytes will llm-q4_k_m.gguf be?",
    },
    "m8-q5-vs-q4": {
        "module": "m8",
        "question": "Q5_K_M stores more bits per weight than Q4_K_M; you measured both. "
                    "Which gets more of the 96 invoice fields right, and by how many?",
    },
    "m8-ppl-order": {
        "module": "m8",
        "optional": True,
        "question": "Will perplexity rank the four files in the order of their bits per weight?",
    },
    "m8-mmap": {
        "module": "m8",
        "optional": True,
        "question": "With the default load, will the Q8_0 run show a smaller peak memory than F16?",
    },
    "m9-weight-error": {
        "module": "m9",
        "question": "You will quantize the same layer by plain rounding, with GPTQ and with AWQ. Which one will have "
                    "the smallest weight error, and which the smallest output error on held-out invoice prompts?",
    },
    "m9-wiki-calibration": {
        "module": "m9",
        "question": "Now fit GPTQ on generic wiki text instead of invoice text. On held-out invoice prompts, will it "
                    "still beat plain rounding by as much as the invoice-fitted GPTQ did?",
    },
    "m9-smooth-alpha": {
        "module": "m9",
        "optional": True,
        "question": "Which alpha between 0.3 and 0.8 will give the best W8A8 output error on each layer?",
    },
    "m9-whole-vs-q4": {
        "module": "m9",
        "optional": True,
        "question": "GPTQ on the whole model with 32 invoice samples: how many of the 96 invoice fields will it get "
                    "right, against Q4_K_M's 89?",
    },
    "m10-three-arms": {
        "module": "m10",
        "question": "At 2-bit weights on the two linear layers, which arm will have the highest test accuracy, and will "
                    "fine-tuning before PTQ (arm B) beat plain PTQ (arm A)?",
    },
    "m10-width": {
        "module": "m10",
        "question": "At 3-bit and 4-bit weights, will QAT beat fine-tune-then-PTQ by as much as at 2 bits?",
    },
    "m10-speed": {
        "module": "m10",
        "question": "Will the converted 2-bit model be faster or slower than float32 at batch 1 on your CPU?",
    },
    "m10-nf4": {
        "module": "m10",
        "optional": True,
        "question": "On one real weight tensor, will NF4 or a plain 4-bit integer grid with the same blocks of 64 "
                    "give the smaller error?",
    },
    "m11-saves-more": {
        "module": "m11",
        "question": "For this model, which saves more peak memory, Q8_0 to Q4_K_M weights or an f16 to q8_0 cache: "
                    "at 512 tokens, and at 32,768 tokens?",
    },
    "m11-cache-quality": {
        "module": "m11",
        "question": "With Q4_K_M weights, will a q8_0 cache and a q4_0 cache each keep the extraction score close "
                    "to the f16 cache?",
    },
    "m11-concurrency": {
        "module": "m11",
        "question": "On your CPU, will four concurrent requests give more output tokens per second than one at a time?",
    },
    "m11-gpu-capacity": {
        "module": "m11",
        "optional": True,
        "question": "With the same 4 GiB cache budget, how many more long requests can run at once with an fp8 cache "
                    "than with the model's bf16 cache?",
    },
    "m11-needle": {
        "module": "m11",
        "optional": True,
        "question": "Will a q8_0 cache and a q4_0 cache each find a code placed early in a long prompt as often as "
                    "the f16 cache?",
    },
    "m12-grid": {
        "module": "m12",
        "question": "Of the 256 codes of FP8 E4M3, how many are finite values, and what is the largest?",
    },
    "m12-four-bits": {
        "module": "m12",
        "question": "On q_proj at about 4.5 bits, which has the lower error: MXFP4 (a power-of-two scale per 32 values) "
                    "or NVFP4 (an E4M3 scale per 16 values and a tensor scale)?",
    },
    "m12-widen": {
        "module": "m12",
        "question": "After one forward pass on this laptop, will the FP8 checkpoint hold less memory than the bfloat16 "
                    "original (942 MiB), about the same, or more?",
    },
    "m12-l4-nvfp4": {
        "module": "m12",
        "optional": True,
        "question": "On an L4, will vLLM run the NVFP4 checkpoint with 4-bit activations, fall back to 16-bit "
                    "activations, or refuse to start?",
    },
    "m12-qdq-off": {
        "module": "m12",
        "optional": True,
        "question": "Run the INT8 QDQ CNN with graph optimizations off: which operators run, and is it faster or "
                    "slower than the FP32 file?",
    },
    "m13-q8-half": {
        "module": "m13",
        "question": "Q8_0 stores about 8 bits per weight where F16 stores 16. What share of the F16 file's bytes will "
                    "Q8_0 save?",
    },
    "m13-survivor": {
        "module": "m13",
        "question": "Which of Q8_0, Q4_K_M and Q3_K_M will pass all three of Priya's rules on your laptop?",
    },
    "m13-opt-endpoint": {
        "module": "m13",
        "optional": True,
        "question": "The fp8 cache doubled the cache capacity and served 120 of 120 requests in every cell. Will it "
                    "pass the quality rules?",
    },
    "m7-one-bright": {
        "module": "m7",
        "optional": True,
        "question": "Add one full-brightness image to the 200 dark ones. What does coat accuracy become?",
    },
}

_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


def step_info(step):
    if step not in STEPS:
        raise KitError(f"unknown step '{step}' (known: {', '.join(sorted(STEPS))})")
    return STEPS[step]


def steps_for(module):
    """The steps `qk check` requires. A step marked optional belongs to an optional lab section."""
    return [step for step, info in STEPS.items() if info["module"] == module and not info.get("optional")]


def matches(predicted, observed):
    """True when both name the same numbers, in any order. Text without numbers is compared as text."""
    a, b = _NUMBER.findall(predicted), _NUMBER.findall(observed)
    if a and b:
        return sorted(float(n) for n in a) == sorted(float(n) for n in b)
    return " ".join(predicted.split()).casefold() == " ".join(observed.split()).casefold()


def read_predictions(path):
    path = Path(path)
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _write(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records))


def record_prediction(path, step, answer):
    info = step_info(step)
    if not answer.strip():
        raise KitError("the prediction is empty")
    records = read_predictions(path)
    if any(r["step"] == step and r["observed"] is not None for r in records):
        raise KitError(f"the result for {step} is already recorded; a prediction cannot change after that")
    record = {"schema": "prediction/1", "step": step, "question": info["question"],
              "predicted": answer.strip(), "observed": None, "matched": None}
    _write(path, [r for r in records if r["step"] != step] + [record])
    return record


def record_observation(path, step, observed):
    step_info(step)
    if not observed.strip():
        raise KitError("the observed result is empty")
    records = read_predictions(path)
    for record in records:
        if record["step"] == step:
            record["observed"] = observed.strip()
            record["matched"] = matches(record["predicted"], record["observed"])
            _write(path, records)
            return record
    raise KitError(f"no prediction for {step} yet: run `qk predict {step} --answer \"...\"` first")
