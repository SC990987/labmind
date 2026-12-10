---
name: consolidate
description: Memory hygiene and self-improvement. Lints memory, merges duplicates, moves lessons through hypothesis / supported / validated / deprecated, turns resolved issues into lessons, promotes general lessons to global memory, and proposes improvements to this project's agent instructions from what went wrong or right.
disable-model-invocation: true
---
<!-- labmind:generated {{version}}: refresh with `labmind init --upgrade-agents` (local edits are overwritten) -->

1. `labmind memory lint`; fix every error.
2. `labmind memory list --type lesson` and `--type technique`: merge near-duplicates; check each lesson's status
   against its evidence (lint enforces counts, you judge independence and scope); deprecate contradicted lessons
   with `deprecated_reason`.
3. Promote lessons and techniques that are validated and general beyond this project:
   `labmind memory promote <id>`.
4. Issues: every resolved or mitigated issue has a troubleshooting lesson (symptom, cause, fix, evidence) and a
   finished report (`labmind writeup <id>` lists nothing to write and no citation problem); open issues untouched
   for a while are re-ranked in the agenda or closed as `wontfix` with a `reason`.
5. Review recent failures and slowdowns (troubleshooting lessons, failed or diverged runs in
   `memory/experiments/runs.jsonl`). Where an instruction would have prevented a recurring mistake, propose an
   edit to CLAUDE.md or to a skill or agent file as a diff for the user to approve. Do not apply it without approval.
6. Update `memory/agenda.md` (current best, open issues, decision log) and summarize what changed.
