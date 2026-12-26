Within 370,000 bytes I would store this layer as 4-bit codes with one scale for every 32 weights: 368,640 bytes, which is 5.00 bits per weight, with the layer output at 21.82 dB on the test sentence.

The other settings that fit are worse: 3 bits in groups of 16 costs the same bytes for 16.00 dB, and 5 bits fits only with one scale for the whole tensor, at 12.32 dB.

If the budget can move by 1,712 bytes, 5 bits with one scale per channel reaches 23.94 dB at 371,712 bytes; all of these figures come from one 13-token sentence, so I would repeat the sweep on more inputs before the decision is final.
