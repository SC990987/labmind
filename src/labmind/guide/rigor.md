# Rigor: fair comparisons and honest claims
What a claim like "we beat the paper" has to survive, and how the test set stays clean.

## Protocol matching (for comparisons with published results)
A comparison is fair only if these match the paper, or the difference is stated with the claim:
- dataset version, train/validation/test split (which rows, not just sizes), feature set;
- preprocessing fitted on which data;
- metric definition and the checkpoint evaluated (best-validation or final);
- number of independent runs behind the published mean and std.
Record the protocol in `benchmarks/<id>.yaml` (`protocol:`) with its source (paper text,
released code), and point configs at the entry: `benchmark: {id: ..., key: ...}`.

## The test set is sealed
- Select models, hyperparameters, checkpoints and ensembles on validation data only.
- Evaluate on test only for pre-registered final candidates, and say why (`--reason`).
  Every access is appended to `memory/experiments/test_ledger.jsonl`; reports print the counts.
- Never change a config after seeing its test result and then evaluate on test again
  without stating it; that is test-set tuning, and the ledger shows it.

## Claims checklist
- [ ] Protocol matches (or differences listed).
- [ ] Enough seeds: ≥3, and as many as the published comparison (often 5).
- [ ] Effect larger than seed noise (Welch) and than evaluation noise (DeLong on test).
- [ ] Compared against the best number in the paper, including supplementary tables,
      not only the headline result.
- [ ] Compute stated: a bigger or longer-trained model "beating" a paper is a different claim
      from a better method at equal budget.
- [ ] Test accesses for the claim listed (from the ledger).
- [ ] A reviewer who did not run the experiments has checked the above (rigor reviewer).

## Wording
"Consistent with the published result" (difference not significant), "significantly better
(p = ..., n = ... seeds)", "better at higher compute (...)". Never "beats" on a single seed.
