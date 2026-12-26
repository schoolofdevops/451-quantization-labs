# Incident: coat accuracy collapsed after the INT8 release

## First divergent layer
The model input `image`, read by `/0/Conv`: 8.6 dB against float, codes cover 0 to 0.5, 32% of tuning pixels clipped.

## Affected class
Coat: 0.848 to 0.416 on the 10,000 test images. Shirt and trouser also fall more than 2 points.

## Evidence
qk diff-layers on 200 tuning images; qk measure quality on the test split, which Parts A and C already used to record the incident, so it is not an independent check; weights identical in both files.

## Fixes tried
Entropy calibration: same file. `--exclude image`: ignored, same sha256 as the regressed file; the name check then refuses it with exit code 2, because `image` is a tensor, not a node. /0/Conv in float: 0.8957 overall, pullover and t-shirt fail. /0/Conv and /3/Conv in float: pass, 5% larger, slower.

## Fix chosen
Recalibrate on representative images: 216,610 bytes, every class within 1.2 points. Roll back to float if any class falls more than 2 points on next month's export.
