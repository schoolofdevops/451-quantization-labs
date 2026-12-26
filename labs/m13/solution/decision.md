## Brief

structured-extraction. Thresholds declared 2026-12-26T17:51:46Z; every record carries manifest 9a40fa083c6b.

## Thresholds

- file_bytes reduction_at_least 0.5
- exact_field drop_at_most 0.0105 (allows 1 of 96 fields)
- peak_rss_bytes at_most 734003200

## Baseline and alternatives

- baseline: llm-f16.gguf
- alternatives: llm-q8_0.gguf, llm-q4_k_m.gguf, llm-q3_k_m.gguf

## Measurements

| file | rule | observed | limit | result |
|---|---|---|---|---|
| llm-q8_0.gguf | file_bytes reduction_at_least | 0.4658 | 0.5 | fail |
| llm-q4_k_m.gguf | file_bytes reduction_at_least | 0.5998 | 0.5 | pass |
| llm-q3_k_m.gguf | file_bytes reduction_at_least | 0.6424 | 0.5 | pass |
| llm-q8_0.gguf | exact_field drop_at_most | 0.01042 (1 field) | 0.0105 | pass |
| llm-q4_k_m.gguf | exact_field drop_at_most | 0 (0 fields) | 0.0105 | pass |
| llm-q3_k_m.gguf | exact_field drop_at_most | 0.3542 (34 fields) | 0.0105 | fail |
| llm-q8_0.gguf | peak_rss_bytes at_most | 801636352 | 734003200 | fail |
| llm-q4_k_m.gguf | peak_rss_bytes at_most | 707837952 | 734003200 | pass |
| llm-q3_k_m.gguf | peak_rss_bytes at_most | 666550272 | 734003200 | pass |

Speed, reported, never gated:
- llm-f16.gguf gen_tokens_per_s gen:32: median 11.1, min 9.396, max 15.6, n 3 (reported, never gated)
- llm-q3_k_m.gguf gen_tokens_per_s gen:32: median 47.09, min 43.75, max 77.73, n 3 (reported, never gated)
- llm-q4_k_m.gguf gen_tokens_per_s gen:32: median 97.95, min 80.12, max 106.8, n 3 (reported, never gated)
- llm-q8_0.gguf gen_tokens_per_s gen:32: median 24.62, min 19.82, max 34.68, n 3 (reported, never gated)
- llm-f16.gguf prompt_tokens_per_s prompt:128: median 189.1, min 130.6, max 202, n 3 (reported, never gated)
- llm-q3_k_m.gguf prompt_tokens_per_s prompt:128: median 287.4, min 195.7, max 295.8, n 3 (reported, never gated)
- llm-q4_k_m.gguf prompt_tokens_per_s prompt:128: median 458.1, min 432.1, max 461.4, n 3 (reported, never gated)
- llm-q8_0.gguf prompt_tokens_per_s prompt:128: median 181.4, min 176.1, max 399.5, n 3 (reported, never gated)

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

ship llm-q4_k_m.gguf

It passes all three rules: 59.98 percent smaller than F16, the same 89 of 96 fields, 675 MiB peak. Its worst template is `re`, unchanged from the baseline. Q8_0 fails the size and memory rules; Q3_K_M loses 34 fields.

## Rollback condition

Go back to llm-f16.gguf if the exact-field share on the weekly sample of 24 real invoices falls below 88 of 96, or if the parser cannot read any single reply.
