## Brief

shared-endpoint. Thresholds declared 2026-12-26T17:57:54Z; every record carries manifest fc87d8c82119.

## Thresholds

- exact_field drop_at_most 0.0105 (allows 1 of 96 fields)
- needle_found at_least 1 (needs 6 of 6 prompts)
- ttft_ms [conc:32/kind:short] p95 at_most 2500

## Baseline and alternatives

- baseline: qwen2.5-7b-kv-auto
- alternatives: qwen2.5-7b-kv-fp8

## Measurements

| file | rule | observed | limit | result |
|---|---|---|---|---|
| qwen2.5-7b-kv-fp8 | exact_field drop_at_most | 0.9792 (94 fields) | 0.0105 | fail |
| qwen2.5-7b-kv-fp8 | needle_found at_least | 0 | 1 | fail |
| qwen2.5-7b-kv-fp8 | ttft_ms at_most | 2374 | 2500 | pass |

Speed, reported, never gated:
- qwen2.5-7b-kv-auto itl_ms conc:32/kind:long: median 211.9, min 90.44, max 287.5, n 120 (reported, never gated)
- qwen2.5-7b-kv-auto itl_ms conc:32/kind:short: median 71.66, min 65.37, max 80.83, n 120 (reported, never gated)
- qwen2.5-7b-kv-auto itl_ms conc:4/kind:long: median 77.25, min 61.37, max 85.36, n 120 (reported, never gated)
- qwen2.5-7b-kv-auto itl_ms conc:4/kind:short: median 58.19, min 58.06, max 59.81, n 120 (reported, never gated)
- qwen2.5-7b-kv-fp8 itl_ms conc:32/kind:long: median 322.5, min 72.02, max 340.2, n 120 (reported, never gated)
- qwen2.5-7b-kv-fp8 itl_ms conc:32/kind:short: median 70.46, min 64.78, max 81.73, n 120 (reported, never gated)
- qwen2.5-7b-kv-fp8 itl_ms conc:4/kind:long: median 76.52, min 59.72, max 86.47, n 120 (reported, never gated)
- qwen2.5-7b-kv-fp8 itl_ms conc:4/kind:short: median 58.06, min 57.9, max 59.88, n 120 (reported, never gated)
- qwen2.5-7b-kv-auto throughput_rps conc:32/kind:long: median 0.5629, n None (reported, never gated)
- qwen2.5-7b-kv-auto throughput_rps conc:32/kind:short: median 2.889, n None (reported, never gated)
- qwen2.5-7b-kv-auto throughput_rps conc:4/kind:long: median 0.3299, n None (reported, never gated)
- qwen2.5-7b-kv-auto throughput_rps conc:4/kind:short: median 0.5172, n None (reported, never gated)
- qwen2.5-7b-kv-fp8 throughput_rps conc:32/kind:long: median 0.7014, n None (reported, never gated)
- qwen2.5-7b-kv-fp8 throughput_rps conc:32/kind:short: median 2.858, n None (reported, never gated)
- qwen2.5-7b-kv-fp8 throughput_rps conc:4/kind:long: median 0.329, n None (reported, never gated)
- qwen2.5-7b-kv-fp8 throughput_rps conc:4/kind:short: median 0.5166, n None (reported, never gated)
- qwen2.5-7b-kv-auto throughput_tokens_per_s conc:32/kind:long: median 72.05, n None (reported, never gated)
- qwen2.5-7b-kv-auto throughput_tokens_per_s conc:32/kind:short: median 369.8, n None (reported, never gated)
- qwen2.5-7b-kv-auto throughput_tokens_per_s conc:4/kind:long: median 42.23, n None (reported, never gated)
- qwen2.5-7b-kv-auto throughput_tokens_per_s conc:4/kind:short: median 66.21, n None (reported, never gated)
- qwen2.5-7b-kv-fp8 throughput_tokens_per_s conc:32/kind:long: median 89.78, n None (reported, never gated)
- qwen2.5-7b-kv-fp8 throughput_tokens_per_s conc:32/kind:short: median 365.9, n None (reported, never gated)
- qwen2.5-7b-kv-fp8 throughput_tokens_per_s conc:4/kind:long: median 42.11, n None (reported, never gated)
- qwen2.5-7b-kv-fp8 throughput_tokens_per_s conc:4/kind:short: median 66.13, n None (reported, never gated)
- qwen2.5-7b-kv-auto ttft_ms conc:32/kind:long: median 2.928e+04, min 1145, max 4.712e+04, n 120 (reported, never gated)
- qwen2.5-7b-kv-auto ttft_ms conc:32/kind:short: median 1302, min 104.6, max 2237, n 120 (reported, never gated)
- qwen2.5-7b-kv-auto ttft_ms conc:4/kind:long: median 2305, min 1120, max 4569, n 120 (reported, never gated)
- qwen2.5-7b-kv-auto ttft_ms conc:4/kind:short: median 345.3, min 94.93, max 354.2, n 120 (reported, never gated)
- qwen2.5-7b-kv-fp8 ttft_ms conc:32/kind:long: median 3001, min 1193, max 3.888e+04, n 120 (reported, never gated)
- qwen2.5-7b-kv-fp8 ttft_ms conc:32/kind:short: median 1299, min 112, max 2448, n 120 (reported, never gated)
- qwen2.5-7b-kv-fp8 ttft_ms conc:4/kind:long: median 2426, min 1189, max 4877, n 120 (reported, never gated)
- qwen2.5-7b-kv-fp8 ttft_ms conc:4/kind:short: median 371.6, min 100.1, max 381.5, n 120 (reported, never gated)

## Failure example

- input: Invoice INV-1661 for $56,000.75 is due on 2 June 2026.
- baseline output: {"invoice": "INV-1661", "amount": 56000.75, "currency": "USD", "due_date": "2026-06-02"}
- candidate output: ```{"invoice":": " INVOICE-1 : due
"{"amount">": 1 = 1 1: due
" {"" due
"{" currency": } USD
"{" " due
"{"due_date":": 20 0 0 0 22 June 2 2` due
```{}
- reason: not-json
- why it matters: the reply does not parse, so the application gets nothing to read

## Decision

keep-baseline

The fp8 cache doubled the cache capacity (74,880 to 149,760 tokens at the 4 GiB budget) and served 24.6 percent more long requests per second at concurrency 32, and it passes the p95 time-to-first-token rule. It also fails both quality rules: 0 of 96 fields and 0 of 6 needles, every reply unreadable. The two servers also used different attention backends, so this capture cannot say whether the cache or the backend broke the replies.

## Rollback condition

Reopen the question when a capture with the same attention backend for both cache types scores at least 95 of 96 fields and 6 of 6 needles on the same 24 messages and 6 prompts; until then the endpoint stays on the auto cache.
