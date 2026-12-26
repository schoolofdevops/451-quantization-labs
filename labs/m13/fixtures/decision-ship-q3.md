# Decision record

## Brief
structured-extraction

## Thresholds
See manifest.json.

## Baseline and alternatives
Baseline llm-f16.gguf; alternatives llm-q8_0.gguf, llm-q4_k_m.gguf, llm-q3_k_m.gguf.

## Measurements
See report/comparison.json.

## Failure example
See report/comparison.json.

## Decision
ship llm-q3_k_m.gguf
It is the smallest file and scores 82 percent.

## Rollback condition
None.
