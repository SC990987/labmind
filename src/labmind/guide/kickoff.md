# Starting from a dataset
How to begin a project that has data and a goal but no paper to reproduce: profile, fix the protocol, baselines first.

Many projects start as "build and train a <model> on this dataset" with no published result on
that data. The loop is the same; the reference point is built here instead of read from a paper.

## 1. Pin down the task
Fill TASK.md from the request and the data: objective, data, primary metric, constraints.
Ask the user only for what the data cannot tell you: which metric matters for their purpose,
the compute budget, where the data lives and whether it may leave that place. "Reference
results" may say `none`; the baselines below then become the reference.

## 2. Profile the data (a small script, kept in the repo)
- Size, shapes, types, units and value ranges; missing, invalid or constant values.
- Target: class balance or distribution, label noise if it can be estimated.
- Structure that a split must respect: groups (same subject, object, event, simulation run),
  time order, spatial or instrumental correlations. Splitting across them leaks.
- Duplicates and near-duplicates, within and across candidate splits.
- What a trivial predictor scores (majority class, mean, a single obvious feature).
Record the facts in TASK.md "Data" with the script's path.

## 3. Fix the protocol before training anything
- Deterministic splits: exact row lists or a seeded rule, grouped or time-ordered if the
  structure demands it. The test split is held out and evaluated only through the test ledger.
- The primary metric in `labmind.yaml` (`primary_metric`, `primary_split`, `metric_mode`), and
  secondary metrics worth logging.
- Seeds: at least 3 for any claim.
- Write the choices and their reasons in the agenda's decision log. Changing the protocol later
  invalidates comparisons, so it deserves the thought now.

## 4. Find the standard recipe
For the requested model family and this kind of data, the literature and global memory usually
hold a standard training recipe (optimizer, schedule, augmentation, normalization, typical
sizes) and known failure modes. Search memory first (`labmind memory search`), then a short
literature pass (`labmind guide literature`). Record what you adopt and from where.

## 5. Baselines first
1. The simplest credible model for the data (a linear model, a small standard network, a
   gradient-boosted model for tabular data): it sets the floor and validates the pipeline.
2. The requested model at the standard recipe, implemented to the training contract
   (`labmind guide training-contract`), with tests and a smoke run.
Save per-example validation outputs so errors can be analyzed later (`labmind guide diagnosis`).

## 6. Hand off and learn
Experiment records for each baseline (hypothesis: "beats the floor by a stated margin"), a
queue (local, or a cluster executor: `labmind guide hpc`), the agenda, the exact command.
After the runs, analyze, and look for structure in the errors: the problems found there,
not the literature in general, decide what to read next (`labmind guide diagnosis`).
