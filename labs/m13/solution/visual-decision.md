## Brief

visual-classifier. Thresholds declared 2026-12-26T18:01:27Z; every record carries manifest 946c57440412.

## Thresholds

- file_bytes reduction_at_least 0.5
- accuracy drop_at_most 0.01 (allows 100 of 10000 images)

## Baseline and alternatives

- baseline: cnn-fp32.onnx
- alternatives: cnn-int8-static.onnx, cnn-int8-narrow.onnx

## Measurements

| file | rule | observed | limit | result |
|---|---|---|---|---|
| cnn-int8-static.onnx | file_bytes reduction_at_least | 0.7387 | 0.5 | pass |
| cnn-int8-narrow.onnx | file_bytes reduction_at_least | 0.7387 | 0.5 | pass |
| cnn-int8-static.onnx | accuracy drop_at_most | -0.0006 (-6 images) | 0.01 | pass |
| cnn-int8-narrow.onnx | accuracy drop_at_most | 0.0537 (537 images) | 0.01 | fail |

Speed, reported, never gated:
- cnn-fp32.onnx latency_ms: median 0.05873, min 0.05317, max 0.2028, n 200 (reported, never gated)
- cnn-int8-narrow.onnx latency_ms: median 0.03117, min 0.03067, max 0.03588, n 200 (reported, never gated)
- cnn-int8-static.onnx latency_ms: median 0.03712, min 0.03471, max 0.2904, n 200 (reported, never gated)

## Failure example

- input: test image 14, label coat
- baseline output: coat
- candidate output: pullover
- reason: wrong-class
- why it matters: the release would call this coat a pullover

## Decision

ship cnn-int8-static.onnx

It is 73.9 percent smaller and its overall accuracy is 0.1 points higher than FP32. The shirt class, already the weakest, lost 1.1 points (0.5990 to 0.5880); this is disclosed and watched, not gated. cnn-int8-narrow.onnx fails the accuracy rule by 5.4 points (it calls coats pullovers).

## Rollback condition

Go back to cnn-fp32.onnx if the weekly shirt-class accuracy on the labelled sample falls below 0.57, or if overall accuracy falls below 0.88.
