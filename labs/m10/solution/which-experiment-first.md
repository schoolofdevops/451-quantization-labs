
## Which experiment first
Accuracy that is poor right after PTQ, on the data the model already serves (this note's case): try QAT first, and keep the
matched fine-tune-then-PTQ arm as the control. A new domain with few labelled examples (the invoice extraction case): try
QLoRA first, an adapter on a frozen quantized base, and keep the same base without the adapter, scored on the same
held-out messages, as the control. In both cases the control gets the same data and the same number of updates.
