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


# A Protocol describes what the caller must provide. A test can supply a
# timer that simply runs each block without measuring how long it takes.
class PhaseTimer(Protocol):
    """The measurements the training step expects from its caller."""

    seconds: dict[str, float]

    def reset(self) -> None: ...

    def phase(self, name: str) -> contextlib.AbstractContextManager[None]: ...


def autocast(cfg: RunConfig) -> contextlib.AbstractContextManager:
    # PyTorch can use 16-bit numbers (bf16) for selected calculations to
    # save memory. The stored weights keep their full 32-bit precision.
    # nullcontext lets the same "with" block run with precision unchanged.
    if cfg.precision == "bf16":
        return torch.autocast(device_type=torch.device(cfg.device).type, dtype=torch.bfloat16)
    return contextlib.nullcontext()


def accumulate_gradients(
    model: Qwen3ForCausalLM, batches: list[Batch], cfg: RunConfig, timer: PhaseTimer
) -> torch.Tensor:
    """Add every batch's share of the update's loss to the gradients."""
    # Each answer token, including the end token, gets an equal vote.
    # Suppose 2 tokens have a total penalty of 4 and 6 more have a total
    # of 6. The mean loss across all 8 tokens is 4/8 + 6/8 = 1.25.
    # Averaging the two batch means would give each token in the first
    # batch three times the influence of a token in the second.
    update_graded = graded_tokens(batches)
    if not update_graded:
        raise ValueError("an update has no graded tokens")

    # Keep the running total on the training device. Reading it into Python
    # after every batch could make the CPU wait for the GPU each time.
    loss = torch.zeros((), device=cfg.device)
    for batch in batches:
        with timer.phase("to_device"):
            tensors = to_tensors(batch, cfg.device)

        # The forward pass makes predictions. Logits are the raw scores
        # for possible next tokens. Targets are the teacher's token IDs.
        with timer.phase("forward"), autocast(cfg):
            logits, targets = answer_logits(model, tensors)
            loss_sum, _ = summed_answer_loss(logits, targets)
            share = loss_sum / update_graded

        # A gradient tells us how the loss would change if a weight moved
        # a little. backward() adds this batch's contribution to each .grad.
        # For one weight, +0.3 then -0.1 leaves +0.2 for AdamW to use.
        # Clearing .grad between batches would lose the first contribution.
        with timer.phase("backward"):
            share.backward()

        # detach() keeps the value for reporting without linking our running
        # total to the calculations PyTorch traced to compute the gradients.
        loss += share.detach()
        # Release the vocabulary-sized scores before allocating the next batch.
        del logits
    return loss  # the update's loss: summed loss ÷ graded tokens


@dataclass(frozen=True, kw_only=True)
class UpdateResult:
    # These measurements describe the model just before the weight change.
    loss: float  # Mean penalty per graded token.
    grad_norm: float  # Combined size of all gradients. For +3 and -4 this is 5.
    learning_rate: float

    # A row with 3 prompt tokens, 2 answer tokens (including the end) and
    # 1 pad contributes 5 real, 1 padding and 2 graded tokens.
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
        # An update is everything we learn from before changing the weights
        # once. A batch is the portion we can process together in memory.
        batches = fill_batches(update, cfg.token_budget, pad_id)

    # The learning rate controls the size of the weight change. Save it
    # now because scheduler.step() will prepare the next update's rate.
    learning_rate = scheduler.get_last_lr()[0]

    # A failed earlier attempt may have left partial gradients. Setting
    # .grad to None discards them while keeping the weights and AdamW's
    # running averages from previous successful updates.
    optimizer.zero_grad(set_to_none=True)
    loss = accumulate_gradients(model, batches, cfg, timer).item()
    grad_norm = total_grad_norm(model)

    # Even a finite loss can produce an infinite gradient during backward.
    # Reject either failure before AdamW can store invalid values in the
    # weights or its running averages. A rejected update uses no schedule step.
    if not (math.isfinite(loss) and math.isfinite(grad_norm)):
        optimizer.zero_grad(set_to_none=True)
        raise FloatingPointError(f"{where}: loss {loss}, gradient norm {grad_norm}")

    with timer.phase("optimizer"):
        optimizer.step()  # Apply all batches' gradients together.
        scheduler.step()  # Advance once per weight change.
        optimizer.zero_grad(set_to_none=True)  # Release the gradients we just used.

    # Copy the timings so resetting the timer for the next update cannot
    # change the measurements we return for this one.
    return UpdateResult(
        loss=loss,
        grad_norm=grad_norm,
        learning_rate=learning_rate,
        real_tokens=sum(b.real_tokens for b in batches),
        padding_tokens=sum(b.padding_tokens for b in batches),
        graded_tokens=graded_tokens(batches),
        seconds=dict(timer.seconds),
    )
