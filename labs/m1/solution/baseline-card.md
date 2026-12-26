# Baseline card

## Model

- Sentiment classifier: DistilBERT fine-tuned on SST-2, ONNX export.
- Repository and revision: as printed by `uv run qk pins`.
- Parameters: 66,955,010.
- Variants compared: FP32 (`model.onnx`) and INT8 dynamic (`model_int8.onnx`), same revision.

## Workload

- Five customer review sentences from `m1/starter/sentences.txt`.
- One sentence at a time (batch 1), CPU only.

## Hardware

- Copy the `device` line that `qk manifest init` printed for your machine.
- Example: Apple M4, 10 cores, 16 GiB RAM.

## Three measurements

| Measurement | FP32 | INT8 |
|---|---|---|
| File size | 255.5 MiB | 64.2 MiB |
| Peak process memory | about 473 MiB | about 171 MiB |
| Sentences with the same label as FP32 | 5 of 5 | 4 of 5 |

- Predicted weight storage (parameters × bits / 8): 255.4 MiB for FP32, 63.9 MiB for INT8.
- The sentence that changed label: "The jacket looks great though the stitching is uneven."
