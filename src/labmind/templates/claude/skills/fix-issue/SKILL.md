---
name: fix-issue
description: Take a problem seen in the runs (an issue) from its evidence to the best model, and tell the user what is happening at every step. Presents the problem and its evidence, finds fixes in the literature and explains how each could help, tests them in experiments, chooses the best fix, updates all memory, runs the final model, and documents the study in a paper-ready report with figures and verified citations. Use as soon as a new issue is recorded, and again whenever a queue that tests an issue's fixes or its final model has finished. Argument: the issue id.
argument-hint: "<issue id>"
---
<!-- labmind:generated {{version}}: refresh with `labmind init --upgrade-agents` (local edits are overwritten) -->

Fix issue: $ARGUMENTS

You lead this study from the problem to the best model the evidence supports, and the user must be able to follow
every decision. Read `labmind guide diagnosis`, `labmind guide reporting` and `labmind guide writing` first, then
the issue (`labmind memory show <id>`). If the user has a writing skill or writing guidelines of their own, they
take precedence over `labmind guide writing` where the two differ.

The issue's `phase` says where the study stands; resume at the step it names. Every step ends the same way: the
report is refreshed (`labmind writeup <id>`) and the step's section of `reports/<id>/README.md` is written, the
issue's `phase` moves on (`labmind memory set <id> phase=<next>`), and the user gets an update in the format
below. Nothing waits for the user except training runs and decisions that belong to them (the compute budget, a
change to the task's protocol or test set). Run one study at a time unless two issues are independent and their
fixes can share a control arm.

## Step 1: the problem and its evidence (phase `evidence`)
1. Check that the issue's Symptom and Diagnosis hold the measurement: the numbers over seeds, the analysis script
   (under `analysis/`), and what was checked and ruled out. Measure what is missing before going on.
2. If a metric captures the problem (error near input borders, recall of a rare class, calibration error on a
   subgroup), name it with `labmind memory set <id> metric=<name> metric_mode=max` (or `min`) and define it in the
   Symptom section. The training code must log it at every validation evaluation; step 3 adds it if it is missing.
3. Save the evidence figures from the analysis script in `reports/<id>/figures/` as PNG and PDF, in the report
   style (`labmind guide reporting`), run `labmind writeup <id>`, and write section 1 of the report.
4. Send update 1. In the first update of a study, also say in two sentences how the study will run: six steps,
   with runs needed at steps 3 and 5. Then set `phase=literature` and continue.

## Step 2: fixes from the literature (phase `literature`)
1. Write the problem's phrasings into the issue's Literature section (the symptom, the suspected mechanism, and the
   names other fields use for it). Then delegate the search to the literature-scout with the issue id, the symptom
   and its numbers, what the diagnosis ruled out, and the setting (data, model, scale). Ask for fixes that address
   the diagnosed mechanism, each with what it changes, the effect reported and in what setting (card id with the
   section or table), its cost, and whether its assumptions hold for this data.
2. Check that every candidate's paper has a card made by `labmind lit get`, that the numbers on it carry
   locations, and that `labmind lit verify <paper ids>` passes.
3. Fill the issue's Candidate fixes (ranked) and its `sources`, and write section 2 of the report: how the search
   was run, a table of the candidates, and why each is tested or set aside. Cite papers as `[@BibTeXKey]`.
4. Ask the reference-checker to review the report (below) and fix what it finds.
5. Send update 2, then set `phase=testing` and continue.

## Step 3: experiments (phase `testing`)
1. Design a screening study: a control arm (the best configuration so far with every fix switched off) and one arm
   per fix, each differing from the control only in its fix's config keys. Use reduced fidelity when full runs are
   expensive, and enough seeds to resolve the expected effect against seed noise (three unless the run records say
   otherwise). Fixes that address different mechanisms may also share an arm.
2. Open one experiment record per arm before any run:
   `labmind memory new experiment --title "<fix>" --set stage=screening --set baseline=<control id>
   --set "sources=[<paper id>, <issue id>]" --set hypothesis="<prediction>"`. State the decision rule on the issue
   metric and on the primary metric, for example: accept if the issue metric improves on the control by more than
   two seed standard deviations and the primary metric falls by no more than one. Link each record:
   `labmind memory set <issue id> experiments+=<experiment id> status=investigating`.
3. Delegate the implementation to the ml-engineer: each fix behind a config switch that defaults to off, the issue
   metric logged at every validation evaluation, tests, a smoke run per arm, and one queue file whose entries carry
   `record: <experiment id>`.
4. Verify that the tests pass, that `labmind queue run <file> --dry-run` lists the intended jobs, and that the
   estimate fits the budget. Set the records to `status=queued queue=<file>`, write the design paragraph of
   section 3, and add the queue to the agenda's In flight.
5. Send update 3 with the exact command and the expected duration, then stop until the runs finish. Submit to a
   cluster only if the user asked you to.

## Step 4: results, the best fix and memory (phase `selection`)
Start here when the screening queue has finished; `/analyze` brings you back.
1. Run `labmind compare <runs or experiment folders> --also <issue metric>` and `labmind writeup <id>`, and look
   at every figure. Apply each experiment's decision rule exactly as written and record the result (supported,
   refuted or inconclusive) with the compare table in each experiment record.
2. Ask the rigor-reviewer for a verdict on the claim that the chosen fix helps: issue metric and primary metric,
   over seeds, against the control.
3. The best fix is the arm that passes its rule with the largest gain on the issue metric and no loss on the
   primary metric. When two fixes pass and address different mechanisms, their combination is the candidate for
   the final model. When none passes, record why in the issue's Diagnosis and go back to step 2 with the next
   candidates, or close the issue as `wontfix` with a `reason`.
4. Update all of memory: each experiment record (status completed, result, runs, effect with uncertainty); the
   issue (status mitigated or resolved as the evidence supports, its Resolution with effect sizes and ids, the
   Candidate fixes marked as tested); a technique note per fix tested (status helps, no-effect or hurts, with Our
   results); a troubleshooting lesson (symptom, cause, fix, evidence) and the new evidence on existing lessons; the
   paper cards' Ideas to test; the agenda (Current best, Decision log, Next up). `labmind memory lint` must be clean.
5. Write sections 4 (the results rule by rule, with the rigor verdict) and 7 (what changed in memory).
6. Send update 4 and continue with step 5.

## Step 5: the final model (phase `final`)
1. The final configuration is the best configuration so far with the chosen fix (or fixes) switched on, at full
   fidelity.
2. Open the final experiment before its runs, with `--set stage=final --set baseline=<experiment of the current
   best>`, a hypothesis and decision rule on the primary metric and the issue metric, at least three seeds (or as
   many as the benchmark uses), and the pre-registered test evaluation: which checkpoint of which runs is evaluated
   on the test split, once, after the runs, and why. If the baseline's runs used other code or another fidelity,
   the queue reruns the baseline too.
3. Implement and queue it (through the ml-engineer if code changes), verify, link it to the issue, set
   `phase=final`, write the plan into section 5, and update the agenda.
4. Send update 5 with the exact command and the expected duration, then stop until the runs finish.

## Step 6: the final report (phase `done`)
1. Compare the final model with its baseline (`labmind compare ... --also <issue metric>`), apply the decision
   rule and get the rigor review. Then run the pre-registered test evaluation exactly as registered with the
   project's evaluation command (`eval_command` in labmind.yaml); the test ledger records it. If it takes long,
   give the user the command instead.
2. Record the outcome: the final experiment completed with its result; the agenda's Current best set to the final
   model (config, validation mean ± std, test value, run ids); the issue resolved or mitigated with `phase=done`;
   lessons updated with the final evidence; `labmind memory lint` clean.
3. Run `labmind writeup <id>`, then write sections 5 and 6 and the Summary. The report is finished when `labmind
   writeup` lists no section to write, no citation problem and no style finding, the reference-checker returns
   PASS on the whole report, and one reading as a referee would leaves no sentence without a specific fact.
4. Send update 6: the final result, where the model's checkpoints are, the report's path, and what comes next
   (the next open issue, or `/next`).

## The reference-checker
Before the user sees a report with new citations (steps 2 and 6), delegate to the reference-checker subagent with
the issue id. It confirms that every cited paper exists and matches its card, and that every claim, number and
quotation the report attributes to a paper is in that paper. Fix each finding and run it again until it returns
PASS. A citation it could not verify is removed, never kept on trust.

## Updates to the user
The user should be able to follow the study from the updates alone. Each update follows the correspondence rules
in `labmind guide writing`:
- The first line, plain: `Issue <id>, step <k> of 6: <step name>`.
- Then short paragraphs, without headings or bold labels: what you did; what you found, with the numbers and the
  figure or table that shows them (give paths); what it means for the model, in words a non-specialist can follow
  (define a technical term the first time it appears); what happens next, and what you need from the user if
  anything (at steps 3 and 5: the exact command and how long it should take).
- A table only to compare several candidates or results.
- The report's path and the section to read, at the end.
- Under about 250 words.
