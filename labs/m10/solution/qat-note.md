# QAT note: 2-bit weights for the returns-desk scanner

## Question
Plain post-training quantization (PTQ) at 2-bit weights drops the clothing classifier from 0.8939 to 0.7716. Does
quantization-aware training (QAT) recover that loss, and is the recovery the fake quantization or only the extra training?

## Arms and settings
Every arm starts from the same weights (start-weights hash 00e12d8f7025). A is PTQ of the pretrained network. B is a float
fine-tune followed by PTQ. C is a fake-quantized fine-tune followed by convert. B and C get the same batches in the same
order, 469 updates of 128 images (60,000 examples), Adam at 1e-4, seeds 1 to 5. Only the two linear layers are quantized:
weights per output channel, activations int8 per row. The two convolutions stay float. Widths: 2 bits (the case), 3 bits,
4 bits (the control). The settings were fixed before the first run and never tuned.

## Results
Test accuracy, mean (min to max) over five seeds, from `qk compare --arms`. All quantized rows are simulated.

| width | A: PTQ | B: fine-tune, then PTQ | C: QAT | float |
|---|---|---|---|---|
| 2 bits | 0.7716 | 0.7557 (0.7329 to 0.7897) | 0.8941 (0.8928 to 0.8953) | 0.8939 |
| 3 bits | 0.8884 | 0.8849 (0.8801 to 0.8911) | 0.8998 (0.8988 to 0.9009) | 0.8939 |
| 4 bits | 0.8926 | 0.8997 (0.8981 to 0.9014) | 0.9004 (0.8999 to 0.9012) | 0.8939 |

## The control
The extra training alone lifts the float network from 0.8939 to 0.9002, so "C beats A" would only show that training
happened. B is the arm with the same training and no fake quantizers. At 2 bits the smallest C run is 0.103 above the
largest A or B run. A against B is not a result: B was below A on three seeds and above it on two. At 4 bits C and B are
within 0.001 of each other, so QAT has nothing to add there.

## Speed and size
The converted 2-bit model is smaller on disk (226,843 bytes against 830,769 for the float state dict; the convolutions are
still float) and slower at batch 1 on this laptop (0.240 ms against 0.089 ms, one thread, measured). It stores 2-bit codes
in an int8 container and does the arithmetic in float. The accuracies above are therefore simulated, not measured on a
low-bit kernel.

## Recommendation
Use QAT for the 2-bit scanner build, and report its accuracy as simulated until the scanner's runtime runs a 2-bit kernel
and the model is measured there, including its speed. If the model slot allows 4-bit weights, ship plain PTQ: it loses
0.0013 against float and QAT adds nothing.
