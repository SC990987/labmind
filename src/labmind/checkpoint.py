"""Checkpoints that make an interrupted run resume as if it had never stopped.

Exact resume needs more than weights: optimizer state, the position inside
the epoch, early-stopping counters and every random number generator in
play (Python, NumPy, torch CPU, CUDA, MPS). :func:`capture_rng_state` and
:func:`restore_rng_state` handle the generators; the training code puts the
rest in the state dict it hands to :meth:`CheckpointManager.save`.

Files are written atomically (temporary file, fsync, rename), so a crash or
power cut mid-save leaves the previous checkpoint intact. Everything stored
is loadable with ``torch.load(weights_only=True)``: NumPy's generator state
is converted to plain lists for that reason.

torch is imported lazily; the rest of labmind does not need it.
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np


def _torch():
    import torch

    return torch


def capture_rng_state() -> dict[str, Any]:
    """State of every RNG the training loop may consume."""
    torch = _torch()
    np_state = np.random.get_state()
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": {
            "kind": np_state[0],
            "keys": np_state[1].tolist(),
            "pos": int(np_state[2]),
            "has_gauss": int(np_state[3]),
            "cached_gaussian": float(np_state[4]),
        },
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    mps = getattr(torch, "mps", None)
    if mps is not None and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        try:
            state["mps"] = torch.mps.get_rng_state()
        except Exception:  # noqa: BLE001 - older torch without MPS RNG access
            pass
    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    torch = _torch()
    if "python" in state:
        py = state["python"]
        random.setstate((py[0], tuple(py[1]), py[2]))
    if "numpy" in state:
        s = state["numpy"]
        np.random.set_state(
            (s["kind"], np.array(s["keys"], dtype=np.uint32), s["pos"], s["has_gauss"], s["cached_gaussian"])
        )
    if "torch" in state:
        torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
    if "mps" in state and getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        try:
            torch.mps.set_rng_state(state["mps"])
        except Exception:  # noqa: BLE001
            pass


class CheckpointManager:
    """Named checkpoints in one directory: ``last.pt``, ``best.pt``, snapshots.

    keep_snapshots: how many ``epoch_XXXX.pt`` snapshots to keep (0 = none).
    """

    def __init__(self, directory: str | Path, keep_snapshots: int = 0):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.keep_snapshots = int(keep_snapshots)

    def path(self, name: str) -> Path:
        return self.directory / f"{name}.pt"

    def exists(self, name: str = "last") -> bool:
        return self.path(name).is_file()

    def save(self, state: dict[str, Any], name: str = "last", snapshot_epoch: int | None = None) -> Path:
        torch = _torch()
        target = self.path(name)
        tmp = target.with_name(f".{target.name}.tmp")
        with open(tmp, "wb") as fh:
            torch.save(state, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
        if snapshot_epoch is not None and self.keep_snapshots > 0:
            snap = self.path(f"epoch_{snapshot_epoch:04d}")
            try:
                if snap.exists():
                    snap.unlink()
                os.link(target, snap)
            except OSError:
                import shutil

                shutil.copy2(target, snap)
            snaps = sorted(self.directory.glob("epoch_*.pt"))
            for old in snaps[: -self.keep_snapshots]:
                old.unlink(missing_ok=True)
        return target

    def load(self, name: str = "last", map_location: Any = "cpu", weights_only: bool = True) -> dict | None:
        path = self.path(name)
        if not path.is_file():
            return None
        torch = _torch()
        return torch.load(path, map_location=map_location, weights_only=weights_only)
