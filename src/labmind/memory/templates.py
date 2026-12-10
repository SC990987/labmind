"""Bodies for new memory documents. The ``<!-- -->`` comments tell the agent
what belongs in each section; they are ignored by search and lint."""

from __future__ import annotations

PAPER = """## TL;DR
<!-- Two or three sentences: what was done, what it achieved, why it matters for this project's task. -->

## Claims
<!-- One bullet per claim: the claim, its evidence, and a verbatim quote with its location
(section, table, figure, equation). Separate what is shown from what is speculated. -->

## Methods and algorithms

## Mathematical formulations
<!-- Key equations in LaTeX, copied from the source with their labels. -->

## Architecture

## Training protocol and hyperparameters
<!-- Everything needed to re-run it: data and splits, preprocessing, initialization, optimizer,
schedules, batch size, stopping rule, number of seeds, compute. Mark each item as
stated / inferred (and from what) / unknown. -->

## Published results
<!-- Exact numbers with uncertainty, number of runs, split and location (Table/Figure).
Put the machine-readable copy in benchmarks/<id>.yaml. -->

## Ambiguities and reproduction notes
<!-- What the paper leaves unspecified or contradicts, and how it was resolved
(released code, other papers, an experiment). -->

## Ideas to test
<!-- Hypotheses this paper suggests for the task, with expected effect, cost and the evidence
behind them. Accepted ones become experiments (labmind memory new experiment). -->

## Citation
"""

TECHNIQUE = """## What it is

## Formulation
<!-- Equations / pseudo-code, with citations. -->

## Reported effects
<!-- Effect sizes reported in the literature, with the setting they were measured in. -->

## Implementation notes

## Our results
<!-- Experiments in this project (and others) that tested it; update status accordingly. -->
"""

EXPERIMENT = """## Hypothesis and prediction
<!-- What we expect, why (cite memory ids / papers), and the decision rule fixed in advance,
e.g. "accept if mean val AUC over 3 seeds improves on the baseline by more than 2 seed-std". -->

## Setup
<!-- Configs and overrides, seeds, fidelity (screening subset or full), baseline, compute estimate,
queue file. -->

## Results
<!-- Paste `labmind compare` output: effect size with uncertainty, cost. -->

## Analysis
<!-- Why it worked or failed; anomalies; whether the decision rule was met. -->

## Follow-ups
"""

LESSON = """## Lesson
<!-- One or two sentences stating the strategy, fix or pitfall as an instruction. -->

## When it applies (and when it does not)

## Evidence
<!-- Experiments and runs (with effect sizes) and sources. Status rules: supported needs one
experiment, validated needs at least two independent confirmations (seeds, settings or projects). -->

## How to apply
<!-- Config snippet, code location or procedure. -->
"""

PLAYBOOK = """## When to use
<!-- Symptoms or situation. -->

## Procedure

## Verification
"""

ISSUE = """## Symptom
<!-- What goes wrong, where (runs, split, which inputs, classes, regions or conditions), how it was
measured, and the numbers (from reports or an analysis script, with its path). Seen in how many seeds? -->

## Diagnosis
<!-- Candidate causes, the checks that tell them apart, and what each check showed. Rule out bugs in
data handling, preprocessing and evaluation first. -->

## Literature
<!-- The problem named as papers name it: several phrasings, including the terms of other fields that
meet the same mechanism. Searches made, and papers that address it (card ids, with the section or
table where the method and its measured effect are reported). -->

## Candidate fixes
<!-- Ranked: method, source, why it fits the diagnosed cause, expected effect, cost, experiment id
once one tests it. -->

## Resolution
<!-- What fixed it (experiment ids, effect with uncertainty, on the metric that showed the problem and
on the primary metric), or why it stays open. Resolved: write a troubleshooting lesson. -->
"""

AGENDA = """## Objective

## Current best
<!-- Config, validation metric (mean ± std over seeds), test metric if evaluated, run ids. -->

## In flight
<!-- Queued or running work: queue file, what it tests, what to look at when it finishes. -->

## Open issues
<!-- Problems seen in the runs (issue ids), ranked by how much they limit the objective. -->

## Next up
<!-- Ranked hypotheses: expected gain, cost, evidence. -->

## Open questions

## Decision log
<!-- Dated one-liners: what was decided and why. -->
"""

BODIES = {
    "paper": PAPER,
    "technique": TECHNIQUE,
    "experiment": EXPERIMENT,
    "lesson": LESSON,
    "playbook": PLAYBOOK,
    "issue": ISSUE,
    "agenda": AGENDA,
}
