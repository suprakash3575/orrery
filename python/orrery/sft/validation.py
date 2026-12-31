"""Check how well the model copies the teacher on boards set aside for validation.

An epoch is one pass through the training examples. After each epoch,
use the same validation boards to compare the model's progress. These
checks leave the model's weights unchanged.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from .data import Batch, Example, fill_batches
from .generate import fits
from .loss import answer_logits, summed_answer_loss
from .movematch import MoveMatchResult, evaluate_move_match
from .sft import autocast
from .sft_config import RunConfig
from .tensors import to_tensors
from .tokenizer import CONTEXT_TOKENS

if TYPE_CHECKING:
    from transformers import Qwen3ForCausalLM


class ValidationData:
    """Prepare the selected boards once, before training, and reuse them every epoch.

    Apply any validation_limit before passing the examples here. Keep the
    configuration with the data so generation uses the cap we checked.
    """

    def __init__(self, examples: list[Example], pad_id: int, cfg: RunConfig) -> None:
        if not examples:
            raise ValueError("validation needs at least one example")

        # A move that takes 5 tokens needs a cap of at least 6. Without
        # the end token, even the right text counts as an unfinished move.
        longest_answer = max(example.answer_length for example in examples)
        if cfg.answer_cap < longest_answer:
            raise ValueError(
                f"answer_cap is {cfg.answer_cap}, but the longest validation answer "
                f"needs {longest_answer} tokens including the end token"
            )

        # Every board gets the same cap. The longest prompt leaves the least
        # room for generation, even if its teacher move is short.
        longest_prompt = max(example.first_answer_token for example in examples)
        if not fits(longest_prompt, cfg.answer_cap):
            raise ValueError(
                f"the longest validation prompt has {longest_prompt:,} tokens and "
                f"answer_cap is {cfg.answer_cap:,}, exceeding the {CONTEXT_TOKENS:,}-token limit"
            )

        # Keep file order for generation even if the caller later shuffles
        # its list. fill_batches sorts a separate copy by length for loss.
        self._examples = examples.copy()
        self._batches = fill_batches(self._examples, cfg.token_budget, pad_id)
        self._cfg = cfg


@dataclass(frozen=True, kw_only=True)
class EpochResult:
    """Record how well the model played and how fast it trained for one epoch.

    move_match_results counts exact moves across all boards and separately
    on boards where the teacher launched a fleet. For example, a model that
    always writes "hold" can match 3 of 4 moves yet miss the only launch.

    To calculate training speed, divide real_tokens by train_seconds.
    Processing 600 tokens in 3 seconds gives 200 tokens per second.
    """

    epoch: int  # Count from 1 in reports.
    validation_loss: float  # Mean penalty per validation answer token.
    move_match_results: MoveMatchResult  # Exact matches overall and on teacher launch turns.
    train_seconds: float  # Excludes validation.
    real_tokens: int  # Training prompts and answers, excluding padding.


def _validation_loss(
    model: Qwen3ForCausalLM, val_batches: list[Batch], cfg: RunConfig, *, where: str
) -> float:
    """Return the model's average penalty for predicting the teacher's next token.

    A token is one piece of the move text or the signal that ends the move.
    At each step, the model sees the board and the correct answer so far.
    The more likely it thinks the next correct token is, the lower the penalty.

    Each answer token counts equally, including the end token. The board
    and any padding added to make rows the same length are excluded.
    Run inside evaluate() so both checks use the configured precision
    and PyTorch can discard each batch's gradient history.
    """
    # Give each answer token equal weight. If two batches have penalties
    # of 4 over 2 tokens and 6 over 6 tokens, the mean is 10 / 8 = 1.25.
    loss_sum = torch.zeros((), device=cfg.device)
    graded = 0
    for batch in val_batches:
        logits, targets = answer_logits(model, to_tensors(batch, cfg.device))
        batch_sum, batch_graded = summed_answer_loss(logits, targets)
        loss_sum += batch_sum
        graded += batch_graded
        del logits  # Release the scores before allocating the next batch.

    # Read the total once. Reject invalid scores before ranking epochs.
    loss = loss_sum.item() / graded
    if not math.isfinite(loss):
        raise FloatingPointError(f"{where}: validation loss is {loss}")
    return loss


def evaluate(
    model: Qwen3ForCausalLM,
    tokenizer: Any,
    data: ValidationData,
    *,
    where: str,
) -> tuple[float, MoveMatchResult]:
    """Return the validation loss and move match results for the same boards.

    For example, suppose the teacher wrote "hold" on one board.

    1. For loss, use the teacher's answer in the batch. Once the model
       has seen "hold", we score how well it predicts the end token.
    2. For move match, show the model only the board.
       It earns a match if it writes "hold" exactly and then stops.

    Pass the epoch label (for example, "epoch 7") as where so a failed
    loss calculation identifies the epoch before we have an EpochResult.
    Full fine-tuning uses the same mode for every layer. The model
    returns to that mode even if either check fails.
    """
    cfg = data._cfg
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode(), autocast(cfg):
            loss = _validation_loss(model, data._batches, cfg, where=where)
            move_match_results = evaluate_move_match(
                model, tokenizer, data._examples, cfg.answer_cap, cfg.eval_boards_per_call
            )
            return loss, move_match_results
    finally:
        # Even a failed validation must leave the caller's model in its original mode.
        model.train(was_training)


def _check_epoch_result(result: EpochResult) -> None:
    """Reject invalid scores before they can influence which epoch wins."""
    if result.epoch < 1:
        raise ValueError("epoch numbers start at 1")

    matches = result.move_match_results
    if matches.total_moves <= 0:
        raise ValueError(f"epoch {result.epoch} needs at least one validation move")
    if not 0 <= matches.matched_moves <= matches.total_moves:
        raise ValueError(f"epoch {result.epoch} has an invalid number of exact matches")
    if not 0 <= matches.teacher_launch_moves <= matches.total_moves:
        raise ValueError(f"epoch {result.epoch} has an invalid number of teacher launches")
    if not 0 <= matches.matched_teacher_launch_moves <= matches.teacher_launch_moves:
        raise ValueError(f"epoch {result.epoch} has an invalid number of launch matches")

    # Every match is either a launch or a hold. With 10 holds on 20 boards,
    # 15 matches and no launch matches would require 15 correct holds.
    hold_moves = matches.total_moves - matches.teacher_launch_moves
    hold_matches = matches.matched_moves - matches.matched_teacher_launch_moves
    if not 0 <= hold_matches <= hold_moves:
        raise ValueError(f"epoch {result.epoch} has an invalid number of hold matches")

    if not math.isfinite(result.validation_loss):
        raise FloatingPointError(f"epoch {result.epoch} validation loss is {result.validation_loss}")
    if result.validation_loss < 0:
        raise ValueError(f"epoch {result.epoch} has a negative validation loss")


def _is_better_epoch(candidate: EpochResult, best: EpochResult) -> bool:
    """Compare the match rates first. Only use the next rule to break a tie."""
    candidate_rate = candidate.move_match_results.overall_match_rate
    best_rate = best.move_match_results.overall_match_rate
    if candidate_rate != best_rate:
        return candidate_rate > best_rate

    if candidate.validation_loss != best.validation_loss:
        return candidate.validation_loss < best.validation_loss

    return candidate.epoch < best.epoch


def best_epoch(results: list[EpochResult]) -> EpochResult:
    """Return the epoch with the highest overall share of exact moves.

    Supply one result per epoch in any order. Use the same validation
    boards and teacher moves every epoch. Both the number of boards
    and the number of turns where the teacher launched must stay fixed.

    If epochs 1 and 2 both match 15 of 20 moves, compare their validation
    losses. Epoch 2 wins with a loss of 0.6 against epoch 1's 0.8. If both
    losses are also equal, epoch 1 wins because it came first.
    """
    if not results:
        raise ValueError("choosing the best epoch requires at least one result")

    # An iterator remembers where we are in the list. For epochs [1, 2, 3],
    # next() takes epoch 1 as our starting point and leaves 2 and 3 for the loop.
    remaining = iter(results)
    best = next(remaining)
    # Check the first result even if it's the only one and the loop never runs.
    _check_epoch_result(best)

    # Each board counts as one move. If the first result covers 20 boards,
    # every other result must also cover 20, even when the leader changes.
    expected_moves = best.move_match_results.total_moves
    expected_launches = best.move_match_results.teacher_launch_moves

    # Start a set with the first epoch number and remember every epoch we
    # check. For [1, 3, 1], we catch the repeated 1 even if epoch 3 leads.
    seen_epochs = {best.epoch}

    # Check each score before comparing it. If epoch 2 beats epoch 1,
    # we compare epoch 3 with epoch 2, the best we've seen so far.
    for candidate in remaining:
        _check_epoch_result(candidate)
        if candidate.epoch in seen_epochs:
            raise ValueError(f"duplicate epoch number {candidate.epoch}")
        seen_epochs.add(candidate.epoch)

        # Check the board count before comparing rates. Matching 8 of 10
        # moves (80%) looks better than 15 of 20 (75%), but the smaller
        # set may have left out the hardest boards.
        actual_moves = candidate.move_match_results.total_moves
        if actual_moves != expected_moves:
            raise ValueError(
                f"epoch {candidate.epoch} has {actual_moves} validation moves, expected {expected_moves}"
            )
        # The model can copy more launches as it learns. The teacher's
        # recorded moves stay fixed, so 5 launch turns must stay 5.
        actual_launches = candidate.move_match_results.teacher_launch_moves
        if actual_launches != expected_launches:
            raise ValueError(
                f"epoch {candidate.epoch} has {actual_launches} teacher launches, expected {expected_launches}"
            )

        if _is_better_epoch(candidate, best):
            best = candidate
    return best
