# The research loop
Seven steps from "where are we" to "what did we learn", and what each one leaves on disk.

New project with data but no paper to start from: `labmind guide kickoff` first.

## 1. Orient (every session, cheap)
- `labmind status` (runs, queues, open issues, agenda), then read `memory/agenda.md` and the
  task file (TASK.md).
- If runs finished since the agenda's "In flight" was written, go to step 6 first.
- Before proposing anything: `labmind memory search "<topic>"` (lessons and past
  experiments may already answer it, including from other projects).

## 2. Research (when a decision needs evidence)
- Delegate to the literature scout when available. Search, triage by abstract, read
  sections selectively, write paper cards. See `labmind guide literature`.
- The best questions come from the runs: an open issue (a measured problem) is searched by
  the names papers give that problem (`labmind guide diagnosis`).
- Forward citations of the key paper (`labmind lit citations <id> --query "<task words>"`)
  are the fastest way to learn whether someone already beat it, and how.

## 3. Hypothesize
- Each hypothesis is an experiment record: `labmind memory new experiment --title ...`
  with the hypothesis, the evidence behind it, the expected effect, the cost, and a
  **decision rule fixed before seeing results**.
- Rank by expected gain per unit of compute. Cheap and decisive first.

## 4. Implement
- Minimal changes to training code and configs; new behaviour behind a config key with
  the old behaviour as default, so earlier configs keep their meaning (and hashes).
- Add or update tests for anything that affects correctness (resume, splits, metrics).

## 5. Smoke-test
- Run every new config for a minute on a data subset (`data.train_limit=...`,
  `train.max_epochs=1`) before queueing it. A queue that fails at 2 a.m. wastes a night.
- Run the project's tests.

## 6. Hand off
- Write `queue/<NNN>-<name>.yaml` (screening runs before full runs; seeds; estimated hours
  from `memory/experiments/runs.jsonl` throughput). Check `labmind queue status <file>`.
- Big batches go to the cluster if the project has a Slurm executor: `executor:` and
  `resources:` in the queue file (`labmind guide hpc`).
- Update the agenda "In flight": what the queue tests, what to look at afterwards.
- Tell the human the exact command and the expected duration. Then stop spending tokens.

## 7. Analyze, then consolidate
- `labmind report`, `labmind compare`, `labmind leaderboard`. See `labmind guide analysis`.
- Look at where the model fails, not only how much: problems become issue records with
  evidence, and each issue is taken through the fix workflow (`labmind guide diagnosis`):
  evidence, fixes from the literature, screening experiments, the best fix with memory
  updated, the final model, and a finished report, with an update to the human after each step.
- Close the loop in memory: experiment record (status, result, runs, effect with
  uncertainty), lessons created or moved along hypothesis → supported → validated (or
  deprecated), technique status, agenda (current best, decision log, next up).
- Refresh the reports of the studies the results belong to (`labmind writeup <id>`) and
  write their sections (`labmind guide reporting`); `reports/README.md` indexes them.
- `labmind memory lint` must be clean of errors before the session ends.
