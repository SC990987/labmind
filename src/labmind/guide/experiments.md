# Designing experiments
Hypotheses with decision rules, cheap screening before expensive confirmation, and queues the human can run unattended.

## One hypothesis, one record
`labmind memory new experiment --title "<what changes>" --set hypothesis="<prediction>"`.
Write the decision rule before results exist, e.g. "adopt if mean validation AUC over 3
seeds exceeds the baseline by more than twice the baseline's seed std". Link `sources`
(papers, lessons, the issue it addresses) and `baseline` (experiment or run id). An experiment
that tests a fix for an issue states its rule on the metric that showed the problem and on
the primary metric, and records its `stage` (`screening`, `confirmation` or `final`).

## Change one thing
Compare against a baseline that differs only in the factor under test. When several factors
must move together, say so in the hypothesis and test the bundle, then ablate.

## Fidelity: screen cheaply, confirm expensively
- Screening: a training subset and fewer epochs (`data.train_limit`, `train.max_epochs`),
  1-2 seeds. Rankings at low fidelity are informative but not decisive; promote the top few.
- Confirmation: the full protocol, at least 3 seeds (5 when comparing against a published
  mean over 5 runs).
- Successive halving is a good default: many configs at low fidelity, the best half at
  higher fidelity, and so on.

## Seeds and noise
Seed-to-seed spread is the yardstick for every effect. Measure it early on the baseline;
an effect smaller than the spread needs more seeds, not a story.

## Budget
Estimate duration from finished runs (`samples_per_second` and `active_seconds` in
`memory/experiments/runs.jsonl`): duration ~ epochs × training rows / samples per second,
plus evaluation. Put `estimated_hours` in the queue. Prefer queues that finish overnight.

## Queues
```yaml
name: q004-depth
description: H3 - does a fifth hidden layer help? Screening, then full.
created_by: agent
estimated_hours: 6
runs:
  - config: configs/screen/dn.yaml
    seeds: [1, 2]
    overrides: ["model.widths=[300,300,300,300,300]"]
    note: H3 screening
    record: E004-depth
```
- Overrides use the CLI grammar: `key=value` (must exist), `+key=value` (new key), `~key` (delete).
- `record` names the experiment record the entry's runs belong to. Reports and the experiment's
  run list use it to group runs, so give every entry one when a queue tests several arms.
- Run ids depend only on config and seed: rerunning a queue skips finished runs and resumes
  interrupted ones. Changing code does not change run ids; use a new `experiment.name` when
  code changes alter what a config means.
- Validate before handing off: `labmind queue run <file> --dry-run`, a smoke run of each
  new config, and the project's tests.
- On a cluster, add `executor:` and `resources:` (sbatch options such as `time`, `mem`, `gres`)
  to the queue; `labmind guide hpc`.
