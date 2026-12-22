"""Set up AdamW, plan its learning rates and measure gradients before each step."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from .data import Example, epoch_updates
from .sft_config import RunConfig

if TYPE_CHECKING:
    from transformers import Qwen3ForCausalLM


def count_updates(examples: list[Example], cfg: RunConfig) -> int:
    """Plan the schedule from lengths alone, without padding any batches."""
    total = sum(
        len(epoch_updates(examples, cfg.tokens_per_update, cfg.seed, epoch, cfg.window))
        for epoch in range(cfg.epochs)
    )
    # A short test run's schedule ends where the run does.
    return min(total, cfg.max_updates) if cfg.max_updates else total


def make_optimizer(model: Qwen3ForCausalLM, cfg: RunConfig) -> torch.optim.Optimizer:
    return torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)


def lr_factor(update: int, warmup: int, total: int) -> float:
    """The share of the peak learning rate for one update, counted from 0."""
    if update < warmup:
        # Rises in equal steps, reaching 1.0 on warm-up's last update.
        return (update + 1) / warmup
    # Progress starts at 0 and reaches 1 after the last update.
    progress = (update - warmup) / max(1, total - warmup)
    return 0.5 * (1 + math.cos(math.pi * progress))


def make_scheduler(
    optimizer: torch.optim.Optimizer, cfg: RunConfig, total: int
) -> torch.optim.lr_scheduler.LambdaLR:
    """Set the first rate now and advance once per successful update."""
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda update: lr_factor(update, cfg.warmup_updates, total)
    )


def total_grad_norm(model: Qwen3ForCausalLM) -> float:
    """The length of all the gradients together, as one long vector."""
    # Written by hand: torch.nn.utils.get_total_norm() is missing from
    # older torch versions.
    norms = [p.grad.detach().norm() for p in model.parameters() if p.grad is not None]
    return torch.linalg.vector_norm(torch.stack(norms)).item()
