"""Set up AdamW, plan its learning rates and measure gradients before each step."""

from __future__ import annotations

import math
from functools import partial
from typing import TYPE_CHECKING

import torch

from .data import Example, epoch_updates
from .sft_config import RunConfig

if TYPE_CHECKING:
    from transformers import Qwen3ForCausalLM


def count_updates(examples: list[Example], cfg: RunConfig) -> int:
    """Plan the schedule from lengths alone, without padding any batches."""
    # The model learns by changing numbers called weights. Each time AdamW
    # changes them, we call that one update. We need a learning rate for
    # each update, so first we count how many times AdamW will run.
    #
    # Imagine 5 examples called A, B, C, D and E. Each has 4 tokens.
    # With tokens_per_update=8, we can fit two examples in each update.
    #
    #   First update     A + B    4 + 4 = 8 tokens    Change the weights once.
    #   Second update    C + D    4 + 4 = 8 tokens    Change them again.
    #   Third update     E                4 tokens    Use the last example too.
    #
    # Reading all 5 examples once is one epoch. If we read them all again,
    # we get another 3 updates. That gives us 6 updates over 2 epochs.
    # We count each epoch separately because when examples have different
    # lengths, changing their order can change which ones fit together.
    total = sum(
        len(epoch_updates(examples, cfg.tokens_per_update, cfg.seed, epoch, cfg.window))
        for epoch in range(cfg.epochs)
    )
    # max_updates=3 stops the run after the first 3 updates.
    # max_updates=0 means no limit, so we use all 6 in the example below.
    return min(total, cfg.max_updates) if cfg.max_updates else total


def make_optimizer(model: Qwen3ForCausalLM, cfg: RunConfig) -> torch.optim.Optimizer:
    # AdamW is the optimizer. Its job is to adjust the model's weights to
    # reduce the loss, the penalty for giving the correct tokens low probabilities.
    #
    # How does it know which way to move a weight? A gradient tells us how
    # the loss would change if we nudged that weight up. AdamW uses this
    # information from the current and earlier updates to choose a change.
    # The learning rate controls how big a step it takes.
    #
    # Weight decay is an extra step that nudges weights toward zero.
    # tiny.toml turns it off with weight_decay=0. To see what it would do,
    # use easy numbers and look at just this part of one update.
    #   Start with a weight of 10.
    #   Learning rate 0.1 × weight decay 0.1 = 0.01, or 1%.
    #   Take away 1% of 10, which is 0.1. The weight is now 9.9.
    # AdamW then applies the change it chose using the gradients.
    return torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)


def lr_factor(update: int, warmup: int, total: int) -> float:
    """The share of the peak learning rate for one update, counted from 0."""
    # Start with small steps, build up to full size, then take smaller
    # steps as training finishes. This function returns the fraction of
    # the full learning rate to use. For example, 0.5 means "use half".
    #
    # Take the 6 updates from count_updates() and warm up for the first 2.
    # Python counts from 0, so the first update is update=0.
    #
    #   Update     Fraction    Learning rate if the full rate is 0.001
    #      0         0.500       0.000500    Start at half the full rate.
    #      1         1.000       0.001000    Finish warming up.
    #      2         1.000       0.001000    The drop starts at the full rate.
    #      3         0.854       0.000854
    #      4         0.500       0.000500    Halfway down the curve.
    #      5         0.146       0.000146    Last weight update.
    #      6         0.000       0.000000    Training is over.
    #
    # The table rounds the numbers for readability. After the last update,
    # keep the rate at zero so the curve cannot bring it back up.
    if update >= total:
        return 0.0
    if update < warmup:
        # Add 1 because the first update is already step 1 of warm-up.
        #   update=0    (0 + 1) / 2 = 0.5    Half the full rate.
        #   update=1    (1 + 1) / 2 = 1.0    The full rate.
        return (update + 1) / warmup
    # How far are we past warm-up? Of the 6 updates, 2 were for warm-up.
    # That leaves 4. At update=4, we've finished 2 of those 4.
    #   progress = (4 - 2) / (6 - 2) = 2 / 4 = 0.5
    progress = (update - warmup) / (total - warmup)
    # Multiplying progress by π traces half a cosine wave, the part that
    # falls smoothly from 1 to -1. Add 1 and halve the result to get a
    # fraction that falls from 1 (full rate) to 0 (finished).
    #   Start      progress=0      0.5 × (1 +  1) = 1.0
    #   Halfway    progress=0.5    0.5 × (1 +  0) = 0.5
    #   End        progress=1      0.5 × (1 -  1) = 0.0
    return 0.5 * (1 + math.cos(math.pi * progress))


def make_scheduler(
    optimizer: torch.optim.Optimizer, cfg: RunConfig, total: int
) -> torch.optim.lr_scheduler.LambdaLR:
    """Set the first rate now and advance once per successful update."""

    # The scheduler tells AdamW which learning rate to use next. LambdaLR
    # is PyTorch's way of letting us supply our own rule, lr_factor().
    #
    # Follow the first two rows of the table above.
    #   1. Creating the scheduler sets the rate to 0.001 × 0.5 = 0.0005.
    #   2. optimizer.step() changes the weights using 0.0005.
    #   3. scheduler.step() sets the next rate to 0.001 × 1.0 = 0.001.
    # Each calculation starts from the full rate of 0.001. That's why
    # the second update gets the full rate even though the first used half.

    # partial() saves warmup and total so PyTorch only needs to supply
    # the update number. With 2 warm-up updates and 6 updates in total,
    # schedule(0) calls lr_factor(0, warmup=2, total=6) and returns 0.5.
    schedule = partial(
        lr_factor,
        warmup=cfg.warmup_updates,
        total=total,
    )

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=schedule)


def _parameters_with_grad(model: Qwen3ForCausalLM) -> list[torch.nn.Parameter]:
    # backward() calculates gradients and stores them in each weight's .grad.
    # Before measuring them, check which weights have a result.
    #   Weight A    .grad = None    Skip it. No result is available.
    #   Weight B    .grad = 0       Keep it. Zero is a valid result.
    #   Weight C    .grad = -4      Keep it. Negative values count too.
    # If every result is missing, stop so we can find out why.
    params = [p for p in model.parameters() if p.grad is not None]
    if not params:
        raise RuntimeError(
            "No gradients found. Check that backward() ran and the model has trainable parameters."
        )
    return params


def total_grad_norm(model: Qwen3ForCausalLM) -> float:
    """The length of all the gradients together, as one long vector."""

    # We want one number that tells us how large all the gradients are
    # together. This number is called the norm. Even when we leave the
    # gradients alone, train_one_update() records it so we can spot large jumps.
    #
    # Suppose two weights have gradients 3 and -4. The sign tells us
    # direction. For size alone, their individual lengths are 3 and 4.
    grads = [p.grad.detach() for p in _parameters_with_grad(model)]
    # With norm_type=2, PyTorch squares both lengths and adds them.
    #   3 × 3 + 4 × 4 = 9 + 16 = 25
    #   The square root of 25 is 5 because 5 × 5 = 25.
    # item() gives us 5.0 as a regular Python number.
    return torch.nn.utils.get_total_norm(grads, norm_type=2).item()


def clip_gradients(model: Qwen3ForCausalLM, max_norm: float) -> float:
    """Limit the combined gradient length and return its original value."""

    # Clipping puts a limit on how large the gradients can be together.
    # Our two gradients [3, -4] have a combined length of 5. tiny.toml
    # sets the limit to 1, so we shrink both to about a fifth of their size.
    #   Multiply both by the same number so they keep the same direction.
    #   1 / 5 = 0.2
    #    3 × 0.2 =  0.6
    #   -4 × 0.2 = -0.8
    # AdamW uses the smaller values [0.6, -0.8]. We return the original
    # length of 5 so the training log shows how large the gradients got.
    # If the length is already below the limit, we leave them alone.
    #
    # If the length is infinite or undefined (NaN), let train_one_update()
    # report which update failed and discard its gradients before AdamW runs.
    return torch.nn.utils.clip_grad_norm_(
        _parameters_with_grad(model), max_norm=max_norm, error_if_nonfinite=False
    ).item()
