# Memory protocol
What goes where, how knowledge earns its status, and how it reaches other projects.

## Where things go
| you have... | write it as | command |
|---|---|---|
| a paper worth keeping | paper card | `labmind lit get <arxiv id>` then edit the card |
| an idea from several papers | technique | `labmind memory new technique --title ...` |
| a hypothesis to test | experiment | `labmind memory new experiment --title ...` |
| a problem seen in runs | issue | `labmind memory new issue --title "<symptom>" --set severity=high` |
| a result that generalizes | lesson (strategy) | `labmind memory new lesson --title ... --set kind=strategy` |
| a bug and its fix | lesson (troubleshooting / pitfall) | `--set kind=troubleshooting` |
| a reusable procedure | playbook | `labmind memory new playbook --title ...` |
| the plan, between sessions | agenda | edit `memory/agenda.md` |

Edit the Markdown body with your file tools; change front matter with
`labmind memory set <id> key=value` (values parse as YAML: `evidence=[E003-depth, run:exp/abc-s1]`).

## Lesson lifecycle
`hypothesis` (from a paper or intuition) → `supported` (one experiment agrees; ≥1 evidence) →
`validated` (≥2 independent confirmations: seeds, settings or projects) → or `deprecated`
(contradicted; keep the file, add `deprecated_reason`). Lint enforces the evidence counts.
`scope` says where it applies (e.g. `[tabular, mlp, small-batch]`); a lesson is only as
general as the settings it was tested in.

## Issue lifecycle
`open` (symptom measured, with evidence) → `investigating` (experiments linked in
`experiments`) → `mitigated` or `resolved` (lint requires the experiment that showed it) →
or `wontfix` (with a `reason`). A resolved issue leaves a troubleshooting lesson behind.
`labmind status` lists open issues, most severe first.

An issue taken through the fix workflow (`labmind guide diagnosis`) also carries `metric` (the
metric that measures the problem, logged by the training code) with `metric_mode` (`max` or
`min`), and `phase`: `evidence` → `literature` → `testing` → `selection` → `final` → `done`.
Its experiments carry `stage`: `screening` for the arms that test fixes, `confirmation` for
full-fidelity checks of a screening result, `final` for the final model. Lint flags a phase
the records do not support (testing without experiments, done without a final experiment or
a report), and `labmind status` shows each study's step.

## Reports
`reports/<id>/` holds the report of a study: an issue's fix workflow, or a single experiment
such as a reproduction. `labmind writeup <id>` creates and refreshes it from memory and the run
records; the narrative is written by hand (`labmind guide reporting`). Reports are outputs,
never the record: decisions and numbers live in memory first, and the report quotes them.

## Evidence references
Experiment ids (`E003-depth`), issues (`I002-label-noise`), runs (`run:<experiment>/<hash>-s<seed>`),
papers (`arxiv:1402.4735`).

## Global memory
`labmind memory promote <id>` copies a lesson, technique, paper or playbook to
`~/.labmind/memory` (or `$LABMIND_HOME/memory`) with its origin. Promote validated lessons
and techniques with general scope. Search covers project and global memory by default
(`--scope project|global` to restrict).

## Hygiene
- Search before writing; update the existing document instead of creating a near-duplicate.
- Keep claims short and sourced; keep speculation in "Ideas" sections.
- `labmind memory lint` before ending a session.
