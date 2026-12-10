# The training contract
How training code (any framework) writes runs that labmind can track, resume, queue and analyze.

## Required behaviour
1. Load the config with `labmind.config.load_config(path, overrides)`; set `cfg["seed"]` from `--seed`.
   Accept `--config`, `--seed`, positional overrides and `--retry-failed` (the queue passes them).
2. Open the run with `Run.start(cfg, config_source=path, overrides=overrides)`. If
   `run.completed`, print a note and exit 0 (queues rely on this).
3. Log with `run.log("train", epoch=, step=, loss=, lr=, samples_per_s=)` every N steps and
   `run.log_eval("val", epoch=, step=, loss=, auc=, ...)` after each evaluation; metric names
   must match `primary_metric` in `labmind.yaml`. `run.event(name, ...)` for notable events.
4. `run.heartbeat(epoch=<epochs completed>, step=<optimizer steps>)` regularly (throttled internally),
   at least every few minutes, also during long evaluations: from another machine (a cluster's
   login node) the heartbeat is how labmind tells a live run from a dead one.
   Eval lines use the same convention: `epoch` = epochs completed when the evaluation ran.
5. Checkpoint with `CheckpointManager(run.checkpoint_dir)`: model, optimizer, epoch, step,
   position within the epoch, early-stopping state, `capture_rng_state()`. On resume, restore
   all of it and `run.event("resume", from_step=step)` before training continues.
6. Wrap the loop in `GracefulInterrupt`: on a stop request, checkpoint, `run.finish("interrupted")`,
   exit with code 3. Divergence (non-finite loss): `run.finish("diverged", reason=...)`, exit 2.
   Exceptions: `run.finish("failed", reason=...)`, exit 1. Success: `run.finish("completed", summary)`, exit 0.
7. Evaluations write `eval/<split>.json` (metrics, `checkpoint`, `evaluated_at`) and
   `eval/<split>_scores.npz` (arrays `y`, `score`) so paired tests and ensembles need no
   re-inference. Add what error analysis needs (row indices, and predictions or per-example
   errors for structured outputs), so problems can be found without retraining
   (`labmind guide diagnosis`). Test-split evaluations call `labmind.tracking.ledger.record_access`.
8. `summary` should include: `params`, `device`, `samples_per_second`, `best` (metric, value,
   epoch), `epochs_completed`, `steps`.

## Skeleton (PyTorch)
```python
from labmind.config import load_config
from labmind.tracking import Run
from labmind.checkpoint import CheckpointManager, capture_rng_state, restore_rng_state
from labmind.interrupt import GracefulInterrupt

cfg = load_config(args.config, args.overrides); cfg["seed"] = args.seed
run = Run.start(cfg, config_source=args.config, overrides=args.overrides, retry_failed=args.retry_failed)
if run.completed:
    raise SystemExit(0)
ckpt = CheckpointManager(run.checkpoint_dir)
state = {"epoch": 0, "step": 0, "batch": 0, "best": None}
if run.resumed and ckpt.exists("last"):
    s = ckpt.load("last")
    model.load_state_dict(s["model"]); opt.load_state_dict(s["optimizer"])
    restore_rng_state(s["rng"]); state = s["state"]
    run.event("resume", from_step=state["step"])
with GracefulInterrupt() as stop:
    for epoch in range(state["epoch"], max_epochs):
        order = epoch_permutation(seed, epoch)        # deterministic per (seed, epoch)
        for b in range(state["batch"], n_batches):
            ...                                       # one optimizer step
            state.update(step=state["step"] + 1, batch=b + 1)
            if stop.requested:
                ckpt.save({"model": ..., "optimizer": ..., "rng": capture_rng_state(), "state": state})
                run.finish("interrupted", reason=stop.signal_name); raise SystemExit(3)
        state.update(epoch=epoch + 1, batch=0)
        ...                                           # evaluate, log_eval, best.pt, early stopping
        ckpt.save({...})                              # last.pt at every epoch end
run.finish("completed", summary={...})
```
Data order must be a function of (seed, epoch), not of a global generator, so a resumed epoch
replays the same batches. Keep `runtime.*` for settings that do not change results (device,
log and checkpoint cadence, time budget, data location on scratch disks): they are excluded
from the run id.

## On a cluster
The same code runs unchanged under Slurm (`labmind guide hpc`). The job script stops a run
with SIGTERM near the time limit, the graceful stop above, and resubmits it when it exits
with code 3. Keep a checkpoint well under the executor's `grace_seconds`. `status.json` records
the host and Slurm job automatically.
