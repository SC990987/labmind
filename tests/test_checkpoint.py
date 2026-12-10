import random

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from labmind.checkpoint import CheckpointManager, capture_rng_state, restore_rng_state  # noqa: E402


def draws():
    return random.random(), float(np.random.rand()), float(torch.rand(1))


def test_rng_roundtrip_through_checkpoint(tmp_path):
    random.seed(1)
    np.random.seed(1)
    torch.manual_seed(1)
    draws()
    mgr = CheckpointManager(tmp_path / "ckpt")
    model = torch.nn.Linear(3, 2)
    mgr.save({"model": model.state_dict(), "rng": capture_rng_state(), "state": {"epoch": 2, "step": 40}})
    expected = draws()
    draws()  # move the generators on
    loaded = mgr.load("last")  # weights_only=True must be able to read it
    restore_rng_state(loaded["rng"])
    assert draws() == expected
    assert loaded["state"] == {"epoch": 2, "step": 40}
    assert torch.equal(loaded["model"]["weight"], model.state_dict()["weight"])


def test_atomic_save_and_snapshots(tmp_path):
    mgr = CheckpointManager(tmp_path / "ckpt", keep_snapshots=2)
    for epoch in range(4):
        mgr.save({"epoch": epoch}, snapshot_epoch=epoch)
    assert mgr.exists("last") and mgr.load("last")["epoch"] == 3
    snaps = sorted(p.name for p in (tmp_path / "ckpt").iterdir() if p.name != "last.pt")
    assert len(snaps) == 2
    assert not [p for p in (tmp_path / "ckpt").iterdir() if p.name.endswith(".tmp")]
    assert mgr.load("missing") is None
