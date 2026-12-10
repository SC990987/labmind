---
name: analyze
description: Analyze training runs that finished or are in progress, decide experiments by their pre-stated rules, find and record problems (issues), continue or start the fix workflow for the issues these runs bear on, and update experimental and procedural memory. Use after a queue has run or when asked how training went.
argument-hint: "[run ids | experiment name | latest]"
---
<!-- labmind:generated {{version}}: refresh with `labmind init --upgrade-agents` (local edits are overwritten) -->

Analyze: $ARGUMENTS (default: everything that finished since `memory/agenda.md` "In flight" was written)

1. `labmind status`; identify the runs, their experiment records and the issues they bear on. An issue at step 3
   (`phase: testing`) or step 5 (`phase: final`) is waiting for exactly these runs. For runs on a cluster,
   `labmind queue status <file>` shows Slurm job states; read the end of `stdout.log` for failures.
2. Delegate to the experiment-analyst subagent with the runs, the experiment ids, the benchmark entry if any, and
   the open issues with their metrics. Ask it to look at where the models fail (`labmind guide diagnosis`), not
   only at the aggregate metric.
3. Review its conclusions. Before stating that anything beats a baseline or a published result, get a verdict from
   the rigor-reviewer subagent and report its caveats.
4. Check that every problem found has an issue record with its symptom, its evidence and, where a metric captures
   it, its `metric`.
5. Check that memory is updated (experiment records, issues, lessons, agenda) and `labmind memory lint` is clean.
6. Write up each experiment these runs decided that is not part of an issue's study (a reproduction, a baseline,
   a planned comparison): `labmind writeup <experiment id>`, then write its sections by `labmind guide reporting`
   and `labmind guide writing` (the user's own writing guidelines take precedence). If it cites papers, the
   reference-checker must return PASS before the user sees it. Issue studies are written up by fix-issue.
7. Report to the user: results with uncertainty, decisions, issues opened, anomalies, and the reports' paths.
8. Without waiting to be asked, continue the fix workflow: invoke the fix-issue skill with the issue id, at step 4
   for an issue whose fix experiments just finished, at step 6 for one whose final model just finished, and at
   step 1 for each new issue. With several new issues, take the most severe first and one at a time, unless they
   are independent; tell the user the order. With no issue to work on, recommend `/next`.
