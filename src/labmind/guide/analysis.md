# Analyzing runs
A diagnosis checklist, the statistics that decide whether a difference is real, and what to write down.

## Read cheaply
`labmind report <runs>` (one run), `labmind compare <experiment or runs>` (seeds pooled,
only differing config keys shown), `labmind leaderboard`. Open `metrics.jsonl` only for a
specific question the reports cannot answer.

## Diagnose each run
1. **State and stop reason**: completed, early stopping, time budget, interrupted, diverged,
   failed (read the tail of `stdout.log` for failures).
2. **Curve shape** (trend over the last evaluations vs noise): still improving means the
   budget, not the method, limited it; plateau then decline means overfitting or a too-high
   learning rate late in training.
3. **Generalization gap** (val loss − train loss): growing gap → regularize, augment, or
   stop earlier; tiny gap with poor metrics → underfitting: capacity, learning rate, or
   longer training.
4. **Schedule**: learning rate at the end (decayed too fast? never decayed?), warmup.
5. **Events**: NaNs or divergence (learning rate, initialization, missing normalization,
   bad data), resumes (check the curve is continuous across them).
6. **Cost**: samples per second against earlier runs; a drop points at data loading,
   evaluation frequency or device fallbacks.
7. **Where it fails**: break the validation error down by input region, target, subgroup or
   condition (`labmind guide diagnosis`). A slice far worse than the mean is a problem to
   record as an issue; it says more about what to try next than the aggregate does.

## Decide whether a difference is real
- Over seeds: `labmind compare` runs Welch's test between config groups. Need ≥2 seeds per
  group; report mean ± std and the difference with its p-value.
- On a second metric: `labmind compare <runs> --also <metric>` (repeatable) adds the metric
  read at the evaluation where the primary metric is best, which is the checkpoint the run
  keeps, so a fix's effect on an issue metric is measured on the model that would ship.
- On the same evaluation events: `labmind delong <run_a> <run_b> --split val` (paired; far
  more sensitive than unpaired comparisons). Requires saved scores.
- Ensembles: `labmind ensemble <runs> --split val`.
- Against a published number: the benchmark comparison in `report`/`compare`, which uses the
  published std and number of runs. A single seed can only be "above the published value".
- State the decision rule's outcome as written in the experiment record, even when it is
  inconvenient.

## Record (in this order)
1. Experiment record: status, result (supported/refuted/inconclusive), runs, effect size with
   uncertainty, cost, anomalies. Paste the compare table.
2. Lessons: new lesson (status hypothesis/supported) or update an existing one's evidence and
   status; deprecate lessons the result contradicts (with `deprecated_reason`).
3. Troubleshooting: when something broke and was fixed, write a pitfall or troubleshooting
   lesson with the symptom, cause and fix; the next project will hit it too.
4. Issues: open one for each new problem with its evidence; update linked issues with the
   result (resolved, mitigated, or still open with what was learned).
5. Agenda: current best, open issues, decision log line, re-ranked next steps.
6. Report: `labmind writeup <id>` for the issue or experiment the runs belong to, then the
   sections the new results change (`labmind guide reporting`).
