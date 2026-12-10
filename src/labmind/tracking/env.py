"""Capture what is needed to reproduce a run: code version (with the diff of a
dirty tree), interpreter, package versions and hardware. Nothing personal
(no hostname, user name or paths outside the project) is recorded, since run
records end up in git.
"""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

from labmind.util import sha256_bytes

PACKAGES = ("torch", "numpy", "scipy", "scikit-learn", "pandas", "pyyaml", "labmind")
MAX_DIFF_BYTES = 5 * 1024 * 1024


def _git(root: Path, *args: str) -> tuple[int, bytes]:
    try:
        proc = subprocess.run(
            ["git", "-C", str(root), *args], capture_output=True, timeout=30, check=False
        )
        return proc.returncode, proc.stdout
    except (OSError, subprocess.TimeoutExpired):
        return 1, b""


def git_state(root: str | Path) -> dict[str, Any]:
    """Commit, branch and dirtiness of the repo at ``root``; the diff of a dirty tree.

    Returns ``{"available": False}`` outside a git repo. ``diff`` (bytes) is
    included for the caller to save next to the run; it is not JSON material.
    """
    root = Path(root)
    code, out = _git(root, "rev-parse", "HEAD")
    if code != 0:
        code_inside, _ = _git(root, "rev-parse", "--is-inside-work-tree")
        if code_inside != 0:
            return {"available": False}
        commit = None  # repo without commits yet
    else:
        commit = out.decode().strip()
    _, branch = _git(root, "rev-parse", "--abbrev-ref", "HEAD")
    _, status = _git(root, "status", "--porcelain")
    lines = [ln for ln in status.decode(errors="replace").splitlines() if ln.strip()]
    untracked = [ln[3:] for ln in lines if ln.startswith("??")]
    modified = [ln[3:] for ln in lines if not ln.startswith("??")]
    diff = b""
    if commit and modified:
        _, diff = _git(root, "diff", "HEAD")
    state: dict[str, Any] = {
        "available": True,
        "commit": commit,
        "branch": branch.decode().strip() or None,
        "dirty": bool(lines),
        "modified": modified[:50],
        "untracked": untracked[:50],
    }
    if diff:
        state["diff_sha256"] = sha256_bytes(diff)
        state["diff_bytes"] = len(diff)
        state["diff"] = diff[:MAX_DIFF_BYTES]
    return state


def package_versions(names: tuple[str, ...] = PACKAGES) -> dict[str, str]:
    out = {}
    for name in names:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return out


def _sysctl(key: str) -> str | None:
    try:
        proc = subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, timeout=5)
        return proc.stdout.strip() or None
    except (OSError, subprocess.TimeoutExpired):
        return None


def hardware() -> dict[str, Any]:
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version.split()[0],
    }
    if sys.platform == "darwin":
        info["cpu"] = _sysctl("machdep.cpu.brand_string")
        mem = _sysctl("hw.memsize")
        if mem and mem.isdigit():
            info["memory_gb"] = round(int(mem) / 2**30, 1)
    else:
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as fh:
                for line in fh:
                    if line.startswith("model name"):
                        info["cpu"] = line.split(":", 1)[1].strip()
                        break
        except OSError:
            pass
    torch = sys.modules.get("torch")  # only describe accelerators if torch is already in use
    if torch is not None:
        try:
            if torch.cuda.is_available():
                info["cuda"] = torch.version.cuda
                info["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
            if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                info["mps"] = True
        except Exception:  # noqa: BLE001 - best effort only
            pass
    return info


SLURM_VARS = {  # what the scheduler allocated; no account or user names
    "job_id": "SLURM_JOB_ID",
    "partition": "SLURM_JOB_PARTITION",
    "cluster": "SLURM_CLUSTER_NAME",
    "nodes": "SLURM_JOB_NUM_NODES",
    "cpus_per_task": "SLURM_CPUS_PER_TASK",
    "gpus_on_node": "SLURM_GPUS_ON_NODE",
    "mem_per_node_mb": "SLURM_MEM_PER_NODE",
}


def scheduler() -> dict[str, Any] | None:
    """The Slurm allocation this process runs in, or None outside Slurm."""
    if not os.environ.get("SLURM_JOB_ID"):
        return None
    return {key: os.environ[var] for key, var in SLURM_VARS.items() if os.environ.get(var)}


def capture(root: str | Path | None = None) -> dict[str, Any]:
    """Environment snapshot for ``meta.json`` (the git diff is returned separately)."""
    env: dict[str, Any] = {"hardware": hardware(), "packages": package_versions(), "argv": sys.argv[:]}
    slurm = scheduler()
    if slurm:
        env["slurm"] = slurm
    if root is not None:
        env["git"] = git_state(root)
    return env
