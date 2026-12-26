# Review of a submission

Planted faults in supplied/peer/submission-a: (1) the quality bar is four fields (exact_field drop_at_most 0.0417), looser than the ticket's one field; (2) Q4_K_M was measured again with 8 threads under a second manifest and the decision was written with --allow-mixed; (3) the rollback condition names no observation ("if users complain").

## Fair controls
Score: 15 / 25
Evidence: `qk decide --verify` reports 24 compared values measured under another manifest (threads 4, now 8) and the decision was written with --allow-mixed. The one file was measured under two protocols, so the comparison is not fair as submitted.

## Task quality and slices
Score: 17 / 25
Evidence: the gated metric is the overall exact_field, the worst slice and a failure example are present, but the bar of 4 of 96 fields is looser than QNT-113's one field and no reason is given for it.

## Runtime evidence
Score: 22 / 25
Evidence: no finding from the kit: memory records carry the file sha256, speeds carry n and spread and are reported, never gated.

## Reproducibility and decision
Score: 14 / 25
Evidence: thresholds are in the manifest and declared before results, but the rollback condition "Roll back to llm-f16.gguf if users complain." names no number or failure to watch for, so nobody could tell when to act.
