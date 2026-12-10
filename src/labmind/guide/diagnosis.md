# Diagnosing problems and finding published fixes
From a symptom in the runs to a literature-backed fix: find structure in the errors, record an issue, name it as papers do, test fixes.

An aggregate metric says how well a model does, not why it falls short. After the first
baselines, most progress comes from finding a specific failure and fixing it, often with a
method that another group, or another field, has already published.

## 1. Look for structure in the errors
After every baseline, and whenever a result disappoints, write a small analysis script (keep
it under `analysis/` for reuse) that loads saved validation outputs (`eval/<split>_scores.npz`
or the per-example predictions the training code saves) and breaks the error down:
- by **position or region of the input** (pixels, time steps, sequence positions, sensor or
  detector location): error maps, error against distance from boundaries or centres;
- by **target**: per-class metrics and confusions, error against target magnitude, the tails,
  calibration (predicted probability against observed frequency);
- by **condition or subgroup**: data source, acquisition period, instrument, simulation versus
  measurement, any metadata column; look for a slice far worse than the mean;
- **over training**: per-slice curves, the epoch where a slice stops improving, loss spikes,
  gradient norms;
- **against references**: a simple baseline on the same slice tells whether the slice is hard
  or the model is wrong there.
A pattern deserves an issue when it is measurable (a number on a slice, a plot), holds across
seeds, and costs enough of the objective to matter.

## 2. Record it as an issue
```
labmind memory new issue --title "<the symptom in plain words>" --set severity=high \
  --set "evidence=[run:<experiment>/<hash>-s1, E002-baseline]"
```
Fill *Symptom* (what, where, how measured, the numbers, the script) and *Diagnosis*:
candidate causes and the checks that tell them apart. Check the cheap explanations first.
A bug in preprocessing, normalization, padding or cropping, label alignment or evaluation
explains more problems than any missing method.

## 3. Name it the way papers do
Papers are written about methods and the problems they solve, in their own field's words, not
in your symptoms. Before searching, write down in the issue's *Literature* section:
- three to six phrasings: the symptom; the suspected mechanism; the names other fields use for
  the same mechanism (signal processing, numerical methods, statistics, computer vision, the
  science of the data, ...);
- the setting: data modality, model family, scale.
Search each phrasing (`labmind lit search`), follow the forward citations of the first relevant
hit (`labmind lit citations`), and read related-work sections, which list competing fixes.
Delegating this to the literature scout works best with the issue id and these phrasings.

## 4. From papers to experiments
For each candidate fix: what it changes, the effect reported and on what setting, its cost,
and whether its assumptions hold for this data. Prefer fixes that address the diagnosed
mechanism over generic tricks. Every paper a fix comes from needs a card made by
`labmind lit get` that passes `labmind lit verify`.

Test the fixes against a control arm: the best configuration so far with every fix switched
off, so each arm differs from the control only in its fix's config keys. Each arm is an
experiment record opened before its runs (`--set stage=screening --set baseline=<control id>`)
whose decision rule is stated on the metric that showed the problem *and* on the primary
metric, so a fix that helps the slice but hurts overall is caught. Name that metric on the
issue (`labmind memory set <issue id> metric=<name> metric_mode=max`, or `min`), have the
training code log it at every validation evaluation, and compare with
`labmind compare <runs> --also <metric>`, which reads it at the checkpoint the primary metric
selects. Queue entries carry `record: <experiment id>`, so reports group runs by experiment.
Link each record: `labmind memory set <issue id> experiments+=<experiment id> status=investigating`.

## 5. Close the loop
- Fixed: the best fix (or a combination of fixes that address different mechanisms) is
  trained at full fidelity as the final model, an experiment with `stage=final`, its baseline
  the current best, and a test evaluation registered before its runs. Then `status=resolved`
  (or `mitigated` when partly fixed), with *Resolution* giving the effect with uncertainty and
  the experiment ids. Write a troubleshooting lesson (symptom, cause, fix, evidence) so later
  projects find it, and a technique note per fix tested.
- Not fixed: record what was tried and why it failed; keep the issue open with the next idea,
  or set `status=wontfix` with a `reason`.
- Either way, the study's report records it: `labmind writeup <issue id>` (`labmind guide reporting`).

## The fix workflow
Steps 1 to 5 run as one study in six steps, and the issue's `phase` records where it stands:

| step | phase | what happens |
|---|---|---|
| 1 | `evidence` | the measurement over seeds, the issue metric, the evidence figures |
| 2 | `literature` | fixes from the literature, each with its card and its reported effect |
| 3 | `testing` | a control arm and one arm per fix, queued (the user runs it) |
| 4 | `selection` | decision rules applied, the best fix chosen, all of memory updated |
| 5 | `final` | the final model at full fidelity, queued (the user runs it) |
| 6 | `done` | the final comparison, the registered test evaluation, the finished report |

After each step the report is refreshed, the phase moves on, and the user gets a short update:
what was done, what was found with its numbers, what it means, and what comes next. Nothing
waits for the user except training runs and decisions that are theirs. In Claude Code the
`fix-issue` skill carries the full procedure and starts as soon as an issue is recorded;
`labmind status` shows each study's step, and `labmind memory lint` flags a phase that its
records do not support.
