"""Shared settings for supervised fine-tuning (SFT).

Seed the run once. Training and validation use the same precision settings
when they ask the model for predictions.
"""

from __future__ import annotations

import contextlib
import random

import torch

from .sft_config import RunConfig


def seed_everything(seed: int) -> None:
    """Seed Python's and torch's shared random generators.

    Call it once, at the start of a run. Training every weight draws nothing
    random today, but a method that adds new weights would start them at
    random values, and those must repeat with the same seed.
    """

    # The shuffle doesn't use these: data.py makes its own generator from the
    # seed, so other random draws can't change the order of the examples.
    random.seed(seed)
    torch.manual_seed(seed)  # the CPU, and every MPS or CUDA device


def autocast(cfg: RunConfig) -> contextlib.AbstractContextManager:
    # PyTorch can use 16-bit numbers (bf16) for selected calculations to
    # save memory. The stored weights keep their full 32-bit precision.
    # nullcontext lets the same "with" block run with precision unchanged.
    if cfg.precision == "bf16":
        return torch.autocast(device_type=torch.device(cfg.device).type, dtype=torch.bfloat16)
    return contextlib.nullcontext()
