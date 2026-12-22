"""Train a language model to copy the teacher's moves (SFT).

SFT, supervised fine-tuning, shows a pretrained model many worked examples
and nudges its weights towards the right answers. Here an example is a board
and the move the teacher played on it.

This module coordinates one weight update across batches. models.py loads
the model, loss.py scores the answers, and adamw.py sets up the optimizer
and its learning rates. The helpers remain available here for callers.
"""

from __future__ import annotations

import contextlib
import math
import random
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import torch

from .adamw import count_updates, lr_factor, make_optimizer, make_scheduler, total_grad_norm
from .data import Batch, Example, fill_batches
from .loss import TensorBatch, answer_logits, graded_tokens, summed_answer_loss, to_tensors
from .sft_config import RunConfig, device_available, load_config

if TYPE_CHECKING:
    from transformers import Qwen3ForCausalLM

__all__ = [
    "RunConfig",
    "TensorBatch",
    "UpdateResult",
    "accumulate_gradients",
    "answer_logits",
    "autocast",
    "count_updates",
    "device_available",
    "graded_tokens",
    "load_config",
    "lr_factor",
    "make_optimizer",
    "make_scheduler",
    "seed_everything",
    "summed_answer_loss",
    "to_tensors",
    "total_grad_norm",
    "train_update",
]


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


class PhaseTimer(Protocol):
    """The measurements the training step expects from its caller."""

    seconds: dict[str, float]

    def reset(self) -> None: ...

    def phase(self, name: str) -> contextlib.AbstractContextManager[None]: ...


def autocast(cfg: RunConfig) -> contextlib.AbstractContextManager:
    # bf16 for the arithmetic only: the stored weights stay fp32.
    if cfg.precision == "bf16":
        return torch.autocast(device_type=torch.device(cfg.device).type, dtype=torch.bfloat16)
    return contextlib.nullcontext()


def accumulate_gradients(
    model: Qwen3ForCausalLM, batches: list[Batch], cfg: RunConfig, timer: PhaseTimer
) -> torch.Tensor:
    """Add every batch's share of the update's loss to the gradients."""
    # For batches with 2 and 6 graded tokens, divide both sums by 8.
    # Averaging the two batch means would give each token in the first
    # batch three times the influence of a token in the second.
    update_graded = graded_tokens(batches)
    if not update_graded:
        raise ValueError("an update has no graded tokens")
    loss = torch.zeros((), device=cfg.device)
    for batch in batches:
        with timer.phase("to_device"):
            tensors = to_tensors(batch, cfg.device)
        with timer.phase("forward"), autocast(cfg):
            logits, targets = answer_logits(model, tensors)
            loss_sum, _ = summed_answer_loss(logits, targets)
            share = loss_sum / update_graded
        with timer.phase("backward"):
            share.backward()  # adds to each weight's .grad
        # Keep only the number for reporting.
        loss += share.detach()
        # Release the vocabulary-sized scores before allocating the next batch.
        del logits
    return loss  # the update's loss: summed loss ÷ graded tokens


@dataclass(frozen=True, kw_only=True)
class UpdateResult:
    loss: float
    grad_norm: float  # before any clipping
    learning_rate: float
    real_tokens: int
    padding_tokens: int
    graded_tokens: int
    seconds: dict[str, float]  # per phase; all 0.0 when timers are off


def train_update(
    model: Qwen3ForCausalLM,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LambdaLR,
    update: list[Example],
    pad_id: int,
    cfg: RunConfig,
    timer: PhaseTimer,
    where: str,
) -> UpdateResult:
    """Train on one update's examples: batch them, accumulate, check, step."""
    timer.reset()
    with timer.phase("batching"):
        # Split for the GPU only: the update's examples are already fixed.
        batches = fill_batches(update, cfg.token_budget, pad_id)
    learning_rate = scheduler.get_last_lr()[0]  # the rate this update uses
    # Start clean even if a previous attempt stopped during backward.
    optimizer.zero_grad(set_to_none=True)
    loss = accumulate_gradients(model, batches, cfg, timer).item()
    grad_norm = total_grad_norm(model)
    # Checked before the step. Raising here leaves the weights and AdamW's
    # state exactly as they were after the last good update.
    if not (math.isfinite(loss) and math.isfinite(grad_norm)):
        optimizer.zero_grad(set_to_none=True)
        raise FloatingPointError(f"{where}: loss {loss}, gradient norm {grad_norm}")
    with timer.phase("optimizer"):
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
    return UpdateResult(
        loss=loss,
        grad_norm=grad_norm,
        learning_rate=learning_rate,
        real_tokens=sum(b.real_tokens for b in batches),
        padding_tokens=sum(b.padding_tokens for b in batches),
        graded_tokens=graded_tokens(batches),
        seconds=dict(timer.seconds),
    )
