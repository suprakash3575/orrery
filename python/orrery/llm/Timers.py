# ruff: noqa: N999
"""Measure the five parts of one SFT weight update."""

import time
from collections.abc import Iterator
from contextlib import contextmanager

import torch


class Timers:
    """Accumulate seconds across all batches in the current update."""

    PHASES = ("batching", "to_device", "forward", "backward", "optimizer")

    def __init__(self, device: str, enabled: bool) -> None:
        self.device = torch.device(device)
        self.enabled = enabled
        self.reset()

    def reset(self) -> None:
        self.seconds = dict.fromkeys(self.PHASES, 0.0)

    def synchronize(self) -> None:
        """Wait for queued work on the training device. CPU work is already complete."""
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elif self.device.type == "mps":
            torch.mps.synchronize()

    @contextmanager
    def phase(self, name: str) -> Iterator[None]:
        """Time a completed block, or just run it when timing is off."""
        if not self.enabled:
            yield
            return

        # A GPU can still be busy when Python moves on. Exclude earlier
        # work at the start and include this block's last operation at the end.
        self.synchronize()
        start = time.perf_counter()
        yield
        self.synchronize()
        self.seconds[name] += time.perf_counter() - start
