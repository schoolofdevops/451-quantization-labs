# Method note: the 4-bit method for the server build

## Question

Which 4-bit method, calibrated on which text, should the server build of the invoice extractor use?

## Layer and data

Layer 12 `self_attn.q_proj` of Qwen2.5-0.5B-Instruct (896 x 896), group size 128, codes -8 to 7. GPTQ and AWQ were fitted on 4,096 rows of invoice text (128 messages) or of WikiText-2 train text (128 chunks). The output error was measured on text no method saw: 24 invoice prompts and 4,096 rows of wiki text. One layer, toy mechanisms, evidence `simulated`: this says what to check on the whole model, it does not replace that check.

## Results

Output SQNR in dB on held-out invoice prompts: RTN 19.7, GPTQ fitted on invoice text 31.3, AWQ fitted on invoice text 20.4. Weight error runs the other way: RTN 6.7e-06, AWQ 7.9e-06, GPTQ 1.5e-05. The pull request's argument (lower weight error) would pick RTN; the output error picks GPTQ.

## Calibration

GPTQ fitted on invoice text fell to 17.1 dB on wiki text, below RTN's 19.9. GPTQ fitted on wiki text gave 20.6 dB on invoice prompts, 10.8 dB below the invoice-fitted one and close to RTN. The calibration text is part of the method.

## Recommendation

Build the server checkpoint with GPTQ calibrated on invoice text. Before it ships, run it through the invoice scorer on the whole model and compare it with the Q4_K_M file. Do not accept a checkpoint calibrated on generic text on its weight error or its perplexity: ask for the calibration text and the output error on held-out invoice prompts.
