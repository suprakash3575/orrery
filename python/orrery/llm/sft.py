"""Train a language model to copy the teacher's moves (SFT).

SFT, supervised fine-tuning, shows a pretrained model many worked examples
and nudges its weights towards the right answers. Here an example is a board
and the move the teacher played on it.

This file holds the pieces of one training run:

    load_config()      reads and checks the TOML file that describes the run
    seed_everything()  makes random draws repeat from run to run
    to_tensors()       turns a batch of plain lists into tensors
    answer_logits()    runs the model, scoring only the tokens it is graded on
    summed_answer_loss() totals the penalty across those tokens
    train_update()     changes the weights once across one or more batches

Loading the model itself is in models.py.
"""

from __future__ import annotations

import contextlib
import math
import random
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import torch
import torch.nn.functional as F

from .data import Batch, Example, epoch_updates, fill_batches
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


@dataclass(frozen=True, kw_only=True)
class TensorBatch:
    """A right-padded batch on one device, with one row per example."""

    # All three tensors have the same shape. Each column describes the
    # same token position across the three tensors. For example, a row
    # with four real tokens needs one pad to match a five-token row.
    #
    #                  board   separator   move    end     pad
    # input_ids            5           6      7      8       8
    # attention_mask       1           1      1      1       0
    # loss_mask        False       False   True   True   False

    # Integer token IDs in the order the model reads them. The end token
    # and padding can share an ID, as both do with 8 above.
    input_ids: torch.Tensor

    # A 1 lets the model use this token as context. A 0 hides padding.
    # The model needs the board and separator to predict the move.
    attention_mask: torch.Tensor

    # True marks a token the model is graded on predicting. Here it must
    # predict 7 after reading 5 and 6, then predict 8 after reading 7.
    # Grading the end token teaches the model when to stop.
    loss_mask: torch.Tensor


def to_tensors(batch: Batch, device: str) -> TensorBatch:
    """Copy the three equally shaped lists to the training device."""

    return TensorBatch(
        input_ids=torch.tensor(batch.input_ids, dtype=torch.long, device=device),
        attention_mask=torch.tensor(batch.attention_mask, dtype=torch.long, device=device),
        loss_mask=torch.tensor(batch.loss_mask, dtype=torch.bool, device=device),
    )


def answer_logits(model: Qwen3ForCausalLM, tensors: TensorBatch) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the logits for the graded tokens only, and the tokens they should predict.

    A logit is the model's raw score for one possible next token. Qwen3
    knows about 150,000 tokens, so scoring every position of a long board
    takes gigabytes, and nearly all of it would be thrown away: only the move
    and its end token are graded. So the model's body runs on everything, and
    its last layer, which makes the logits, runs on the graded positions only.

    Example: one row, with a prompt of 2 tokens and an answer of 2.
        position     0   1   2   3
        token        5   6   7   8
        loss_mask    0   0   1   1
    The model has read 5 6 when it predicts the 7, and 5 6 7 when it predicts
    the 8. So the 7 is scored at position 1 and the 8 at position 2, and the
    result is 2 rows of logits with targets [7, 8].
    """

    # Batches are padded on the right, so each row's real tokens sit at
    # positions 0, 1, 2… and the model's own position numbering is right.
    hidden = model.model(
        input_ids=tensors.input_ids,
        attention_mask=tensors.attention_mask,
        # The cache saves work when writing one token at a time. Training
        # reads each row whole, once, so it would only take up memory.
        use_cache=False,
    ).last_hidden_state  # (rows, columns, hidden size)

    # hidden[t] is the model's summary after reading token t, so it predicts
    # token t + 1. Drop the last state (it predicts past the end) and the
    # first token (nothing predicts it), and index i of both now lines up.
    # Using hidden[:, 1:] instead would grade the model on a token it has
    # already read.
    states = hidden[:, :-1]
    targets = tensors.input_ids[:, 1:]
    graded = tensors.loss_mask[:, 1:]

    # Indexing with a true/false mask keeps the graded positions only and
    # joins the rows: (graded tokens, hidden size).
    logits = model.lm_head(states[graded])  # (graded tokens, vocabulary)
    return logits, targets[graded]


def summed_answer_loss(logits: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Return the total penalty and number of graded tokens in this batch."""
    # There is one target ID per graded position, including each end token.
    graded = targets.numel()
    if graded == 0:
        raise ValueError("a batch has no graded tokens")

    # Keep the sum as a tensor so PyTorch can trace it back to the weights.
    loss_sum = F.cross_entropy(logits.float(), targets, reduction="sum")
    return loss_sum, graded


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


def graded_tokens(batches: list[Batch]) -> int:
    # [1:] matches answer_logits()'s shift. Position 0 is always board,
    # so it never changes the count; it just keeps the two rules the same.
    return sum(sum(row[1:]) for batch in batches for row in batch.loss_mask)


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


def total_grad_norm(model: Qwen3ForCausalLM) -> float:
    """The length of all the gradients together, as one long vector."""
    # Written by hand: torch.nn.utils.get_total_norm() is missing from
    # older torch versions.
    norms = [p.grad.detach().norm() for p in model.parameters() if p.grad is not None]
    return torch.linalg.vector_norm(torch.stack(norms)).item()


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
