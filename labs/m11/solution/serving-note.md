# Serving note: cache precision for the invoice-extraction service

## Question

The invoice-extraction service runs Qwen2.5-0.5B-Instruct on a CPU box. Which memory change should we make first,
and is it safe to shrink the KV cache?

## Memory breakdown

Peak memory is the weights plus the KV cache plus the compute buffer. The reported cache matched the estimate in all
eight runs. Moving from Q8_0 to Q4_K_M weights removed about 127 MiB at every context. Moving the cache from f16 to
q8_0 removed a few MiB at 512 tokens and a few hundred at 32,768 tokens.

## Which change saves more

At a short context the weights step saves far more. As the context grows the cache grows in a straight line while the
weights stay fixed, so the cache step catches up and then passes the weights step in the runtime's own figures. Peak
resident memory moves less cleanly than the reported parts, so I read the reported parts for the comparison.

## Cache precision and quality

With Q4_K_M weights, the f16 and q8_0 caches gave the same field score. The q4_0 cache scored near zero on this model.
Keeping K at f16 and storing only V as q4_0 kept the score, so on this model the K cache is the part that cannot be
shrunk to 4 bits. This is one model on one platform (macOS arm64); another model may behave differently, so repeat the
test before relying on it.

## Serving trace

Both traces answered all 16 requests. With four slots the server had four requests in flight, but the output rate did
not rise in a way I would plan capacity on, because all four slots share the same four CPU threads. Each statistic is
from 16 requests, so I report medians and maxima and no 95th percentile.

## Recommendation

Ship Q4_K_M weights with a q8_0 cache. Do not use a q4_0 K cache. Keep the context at the size the service needs, and
repeat the quality check on the real invoice set before a rollout.
