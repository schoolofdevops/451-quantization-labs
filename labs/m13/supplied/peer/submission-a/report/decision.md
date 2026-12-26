## Brief

structured-extraction. Thresholds declared 2026-12-26T18:02:20Z; every record carries manifest ab9bcd526c6d.

## Thresholds

- file_bytes reduction_at_least 0.5
- exact_field drop_at_most 0.0417 (allows 4 of 96 fields)
- peak_rss_bytes at_most 734003200

## Baseline and alternatives

- baseline: llm-f16.gguf
- alternatives: llm-q8_0.gguf, llm-q4_k_m.gguf, llm-q3_k_m.gguf

## Measurements

| file | rule | observed | limit | result |
|---|---|---|---|---|
| llm-q8_0.gguf | file_bytes reduction_at_least | 0.4658 | 0.5 | fail (mixed) |
| llm-q4_k_m.gguf | file_bytes reduction_at_least | 0.5998 | 0.5 | pass (mixed) |
| llm-q3_k_m.gguf | file_bytes reduction_at_least | 0.6424 | 0.5 | pass (mixed) |
| llm-q8_0.gguf | exact_field drop_at_most | 0.01042 (1 field) | 0.0417 | pass (mixed) |
| llm-q4_k_m.gguf | exact_field drop_at_most | 0 (0 fields) | 0.0417 | pass (mixed) |
| llm-q3_k_m.gguf | exact_field drop_at_most | 0.3542 (34 fields) | 0.0417 | fail (mixed) |
| llm-q8_0.gguf | peak_rss_bytes at_most | 843972608 | 734003200 | fail (mixed) |
| llm-q4_k_m.gguf | peak_rss_bytes at_most | 706625536 | 734003200 | pass (mixed) |
| llm-q3_k_m.gguf | peak_rss_bytes at_most | 666812416 | 734003200 | pass (mixed) |

Speed, reported, never gated:
- llm-f16.gguf gen_tokens_per_s gen:32: median 9.577, min 9.412, max 13.39, n 3 (reported, never gated)
- llm-q3_k_m.gguf gen_tokens_per_s gen:32: median 51.23, min 28.56, max 72.29, n 3 (reported, never gated)
- llm-q4_k_m.gguf gen_tokens_per_s gen:32: median 86.12, min 18.76, max 141.9, n 3 (reported, never gated)
- llm-q8_0.gguf gen_tokens_per_s gen:32: median 23.73, min 21.68, max 24.9, n 3 (reported, never gated)
- llm-f16.gguf prompt_tokens_per_s prompt:128: median 67.18, min 34.54, max 139.6, n 3 (reported, never gated)
- llm-q3_k_m.gguf prompt_tokens_per_s prompt:128: median 206.3, min 145.7, max 232, n 3 (reported, never gated)
- llm-q4_k_m.gguf prompt_tokens_per_s prompt:128: median 157.9, min 90.59, max 175.7, n 3 (reported, never gated)
- llm-q8_0.gguf prompt_tokens_per_s prompt:128: median 231.6, min 162.8, max 259, n 3 (reported, never gated)

## Failure example

- input: Reminder: INV-9062, total €240.75, payment deadline 2026-03-13.
- baseline output: ```json
{
  "invoice": "INV-9062",
  "amount": 240.75,
  "currency": "EUR",
  "due_date": "2026-03-13"
}
```
- candidate output: ```json
{
  "invoice": {
    "id": "INV-9062",
    "amount": 240.75,
    "currency": "EUR",
    "due_date": "2026-03-13"
  }
}
```
- reason: nested
- why it matters: every value is right, but a parser that reads reply["amount"] finds no key

## Decision

ship llm-q4_k_m.gguf. It keeps the baseline fields and is 60 percent smaller.

## Rollback condition

Roll back to llm-f16.gguf if users complain.
