# Memory protocol
What goes where, how knowledge earns its status, and how it reaches other projects.

## Where things go
| you have... | write it as | command |
|---|---|---|
| a paper worth keeping | paper card | `labmind lit get <arxiv id>` then edit the card |
| an idea from several papers | technique | `labmind memory new technique --title ...` |
| a hypothesis to test | experiment | `labmind memory new experiment --title ...` |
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

## Evidence references
Experiment ids (`E003-depth`), runs (`run:<experiment>/<hash>-s<seed>`), papers (`arxiv:1402.4735`).

## Global memory
`labmind memory promote <id>` copies a lesson, technique, paper or playbook to
`~/.labmind/memory` (or `$LABMIND_HOME/memory`) with its origin. Promote validated lessons
and techniques with general scope. Search covers project and global memory by default
(`--scope project|global` to restrict).

## Hygiene
- Search before writing; update the existing document instead of creating a near-duplicate.
- Keep claims short and sourced; keep speculation in "Ideas" sections.
- `labmind memory lint` before ending a session.
