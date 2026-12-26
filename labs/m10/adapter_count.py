"""Count what a LoRA adapter trains on the course LLM, with PEFT, and what loading it in 4 bits costs in memory.

Usage (torch environment of optional section 1):  python -I m10/adapter_count.py --rank 8 16 64

Loads Qwen2.5-0.5B-Instruct in float32 (about 2 GB of memory) from the pinned checkpoint, wraps it with a LoRA adapter on
all seven linear layer types of its 24 layers for each rank, and prints the trainable parameters. Then it loads the model
again in 4-bit NF4 with double quantization and counts the adapter on that base. Exit codes: 0 done, 2 could not do it.
"""

import argparse
import logging
import sys
import warnings
from pathlib import Path

logging.disable(logging.WARNING)
warnings.filterwarnings("ignore")

import torch

MODEL = Path(__file__).resolve().parents[1] / ".cache" / "models" / "qwen2.5-0.5b-instruct"
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad), sum(p.numel() for p in model.parameters())


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--rank", type=int, nargs="+", default=[8, 16, 64])
    args = parser.parse_args(argv)
    try:
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig
        from transformers.utils import logging as transformers_logging
        transformers_logging.disable_progress_bar()
        base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
        total = sum(p.numel() for p in base.parameters())
        print(f"base model: {total:,} parameters, float32 footprint {base.get_memory_footprint():,} bytes")
        for rank in args.rank:
            peft_model = get_peft_model(base, LoraConfig(r=rank, lora_alpha=16, target_modules=TARGETS, task_type="CAUSAL_LM"))
            train, whole = trainable(peft_model)
            print(f"rank {rank:>2}, all {len(TARGETS)} linear types in 24 layers: {train:,} trainable of {whole:,} "
                  f"({100 * train / whole:.2f}%)")
            peft_model.unload()
        small = get_peft_model(base, LoraConfig(r=16, lora_alpha=16, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
        print(f"rank 16, q_proj and v_proj only: {trainable(small)[0]:,} trainable")
        zero = all(p.abs().sum().item() == 0 for n, p in small.named_parameters() if "lora_B" in n)
        print(f"every B matrix starts at zero: {'yes' if zero else 'no'}")
        small.unload()
        del base
        quantized = AutoModelForCausalLM.from_pretrained(
            MODEL, device_map="cpu", quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16))
        print(f"4-bit NF4 base: footprint {quantized.get_memory_footprint():,} bytes")
        on_4bit = get_peft_model(quantized, LoraConfig(r=16, lora_alpha=16, target_modules=TARGETS, task_type="CAUSAL_LM"))
        first = next(p for p in on_4bit.parameters() if p.requires_grad)
        print(f"rank 16 on the 4-bit base: {trainable(on_4bit)[0]:,} trainable, stored as {str(first.dtype).replace('torch.', '')}")
    except Exception as e:
        print(f"adapter_count: {type(e).__name__}: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
