# Running on a Slurm cluster
Executors, queues and other jobs on Slurm, sizing requests, time limits and resubmission, liveness across nodes.

## Configure an executor (labmind.yaml)
```yaml
executor: local                # default for queues; a queue file or --executor can pick another
executors:
  cluster:                     # any name
    kind: slurm
    setup: |                   # shell lines run on the compute node before the command
      module load python/3.11
      source /path/to/project/.venv/bin/activate
    python: python             # what {python} means on the nodes (default: the interpreter running labmind)
    grace_seconds: 600         # checkpoint this long before the time limit, then resubmit
    max_resubmits: 20
    sbatch:                    # any sbatch long option; true means a bare flag
      account: <allocation>
      partition: <partition>
      time: "24:00:00"
      gres: gpu:1
      cpus-per-task: 8
      mem: 32G
```
`labmind executors` checks the file and shows the result. The project, its environment and the
data must be on a filesystem the compute nodes can read. Use the login node to submit, check
and analyze; never train on it.

## Queues on the cluster
- In the queue file, `executor: cluster` and optionally `resources:` (sbatch options merged over
  the executor's), also per entry for runs that need more memory or time.
- `labmind queue run queue/<file>.yaml` submits one Slurm job per pending run and returns.
  Per run: the script `runs/<run>/slurm/submit.sbatch`, Slurm's log `runs/<run>/slurm/<job>.out`,
  the training output `runs/<run>/stdout.log`, and every submission, start, end and resubmission
  in `runs/<run>/slurm/jobs.jsonl`.
- `labmind queue status queue/<file>.yaml` shows run states with Slurm job ids and states
  (`queued` while a job waits); `labmind job list` lists every submission.
- Running `queue run` again submits only what is not completed, running or queued. That is how
  to recover after failures, cancellations or node problems; runs resume from their checkpoints.
- `--dry-run` prints the first job's script and every command without submitting. It works on
  any machine, so queues can be checked before they reach the cluster.

## Time limits and resubmission
Slurm sends USR1 `grace_seconds` before the time limit. The job script then asks the run to
stop (SIGTERM: it checkpoints and exits with code 3) and, if it did, resubmits itself, up to
`max_resubmits` times. A run of any length therefore fits in jobs of any length. Set
`grace_seconds` to several times what one checkpoint takes, and the time limit so that each
job covers several epochs. `scancel <job>` stops a run cleanly without resubmission;
preemption does the same unless the cluster requeues the job, in which case the requeued job
takes over its run.

## Other jobs
Data preparation, evaluation, analysis, sweep drivers:
```
labmind job submit --name prep --time 2:00:00 --sbatch mem=64G -- {python} scripts/prepare_data.py --out data/
```
The script is built from the executor (setup, account, partition) with your options on top.
Logs go to `runs/_jobs/<name>-<job>.out`. `--write slurm/prep.sbatch --dry-run` saves the script
without submitting, for review or reuse. One quoted argument is used as shell text
(`-- "{python} a.py && {python} b.py"`). Prefer this to hand-written scripts, so every job
shares the tested environment setup.

## Sizing requests
- Measure before asking: a short smoke run gives samples per second, peak memory and
  checkpoint time. Request about 1.3 × the expected time (or rely on resubmission) and
  1.5 × the peak memory.
- Throughput differs between GPU types. Compare speed only within one type (`device` and the
  GPU name are recorded with each run) and pin the type when it matters (`gres` with a type,
  or `constraint`).
- Exact resume holds on the same hardware and software. Across GPU types or library versions,
  results can differ in the last digits, so keep the segments of a run on one type when that
  matters.
- Many small runs: put them in one queue; the scheduler runs them side by side within your limits.
- If reading data from the shared filesystem limits throughput, copy it to node-local scratch
  in `setup` and point the code at it through a `runtime.*` setting, which leaves run ids unchanged.

## Liveness across machines
`status.json` records which process trains a run: pid, a hash of the host name, and the
Slurm job id and node. On another machine the pid means nothing, so labmind goes by the
Slurm job state (where `squeue` exists) and by the heartbeat: a run is `stale` after 30
minutes without one. A run's own requeued job takes the run over at once. Training code
must heartbeat at least every few minutes, also during long evaluations.

## Agents on a cluster
Submitting spends the user's allocation: submit only when the user asked, otherwise give the
exact command. Check with `labmind queue status` and `labmind job list`; for failures, read the
end of `stdout.log` and the Slurm log.
