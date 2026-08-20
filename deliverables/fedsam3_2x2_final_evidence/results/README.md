# FedSAM3 formal 2x2 evidence package

This package contains 12 completed cells: four routing/FedProx settings across seeds 3407, 3408, and 3409.

## Checkpoint rule

Primary paper checkpoint: `final_model.pth` at round 60.
`best_model.pth` is excluded from the primary comparison. The original per-cell verifier checked the final model against the round-60 and latest checkpoints and re-evaluated it on the complete validation/test contract.

## Reproduction

1. Read each cell's `final_metrics.csv` for seed-level paper values.
2. Recompute group means and sample standard deviations from the three seed rows.
3. Use `round_metrics.csv` or `round_metrics.json` for round-level curves.
4. Use `formal_verification.json` to trace each value to the re-evaluated final checkpoint and hashes.
