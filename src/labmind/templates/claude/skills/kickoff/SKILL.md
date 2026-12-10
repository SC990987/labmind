---
name: kickoff
description: Start an ML project from a dataset and a goal, with or without a paper to reproduce. Profiles the data, fixes the evaluation protocol, finds the standard recipe for the requested model, builds baselines in contract-following training code, smoke-tests them and queues the first runs. Use when a task begins as "build and train a <model> on this data".
argument-hint: "<goal, e.g. 'train a <model> to predict <target> from data/...'>"
disable-model-invocation: true
---
<!-- labmind:generated {{version}}: refresh with `labmind init --upgrade-agents` (local edits are overwritten) -->

Kick off: $ARGUMENTS

Follow `labmind guide kickoff`. In short:

1. Orient: `labmind status`, TASK.md, and `labmind memory search "<data type> <model family> <task>"`;
   global memory may hold lessons from earlier projects. Fill TASK.md (objective, data, metric and protocol,
   constraints) from the request. Ask the user only what the data cannot tell you: the metric that matters to
   them, the compute budget (local machine or a cluster executor, `labmind executors`), where the data lives.
2. Profile the data with a small script kept in the repo: sizes, types, units, missing values, target
   distribution, duplicates, and structure a split must respect (groups, time, spatial or instrument
   correlations). Record the facts in TASK.md.
3. Fix the protocol before any training: deterministic splits, the held-out test split (test ledger only),
   `primary_metric` in `labmind.yaml`, seeds. Log the choices and reasons in the agenda's decision log.
4. Ask the literature-scout for the standard training recipe and known failure modes of this model family on
   this kind of data (no reproduction needed), unless validated lessons already cover it.
5. Delegate to the ml-engineer: data pipeline, a simple baseline model, then the requested model at the
   standard recipe, all following `labmind guide training-contract`. Per-example validation outputs are
   saved for error analysis. Tests and smoke runs.
6. Open an experiment record per baseline (hypothesis, decision rule), write the queue (local, or the cluster
   executor with resources: `labmind guide hpc`), update the agenda, and give the user the exact command and
   the expected duration.
7. Tell the user what comes after the runs: `/analyze`. Problems found there become issues, and the fix-issue
   workflow takes each one from its evidence to the best model, with a report in `reports/`.
