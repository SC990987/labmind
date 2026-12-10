"""Graceful interruption for long training loops.

Inside ``with GracefulInterrupt() as stop:``, the first Ctrl-C (SIGINT) or
SIGTERM only sets ``stop.requested``; the loop notices at the next step,
writes a checkpoint and exits cleanly, so rerunning the same command resumes.
A second Ctrl-C raises KeyboardInterrupt immediately.
"""

from __future__ import annotations

import signal
import sys
import threading


class GracefulInterrupt:
    def __init__(self, signals: tuple[int, ...] = (signal.SIGINT, signal.SIGTERM), quiet: bool = False):
        self.signals = signals
        self.quiet = quiet
        self.requested = False
        self.signal_name: str | None = None
        self._previous: dict[int, object] = {}

    def request(self, reason: str = "requested") -> None:
        """Ask the loop to stop (used by tests and step/time budgets)."""
        self.requested = True
        self.signal_name = self.signal_name or reason

    def _handler(self, signum, frame):  # noqa: ARG002
        if self.requested and signum == signal.SIGINT:
            raise KeyboardInterrupt
        self.requested = True
        self.signal_name = signal.Signals(signum).name
        if not self.quiet:
            print(
                f"\n[labmind] {self.signal_name} received: saving a checkpoint and stopping "
                "(press Ctrl-C again to abort without saving)",
                file=sys.stderr,
                flush=True,
            )

    def __enter__(self) -> "GracefulInterrupt":
        if threading.current_thread() is threading.main_thread():
            for sig in self.signals:
                self._previous[sig] = signal.getsignal(sig)
                signal.signal(sig, self._handler)
        return self

    def __exit__(self, *exc) -> bool:
        for sig, handler in self._previous.items():
            signal.signal(sig, handler)
        self._previous.clear()
        return False
