"""Score only the teacher's answer and its end token."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from .data import Batch
from .tensors import TensorBatch

if TYPE_CHECKING:
    from transformers import Qwen3ForCausalLM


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


def graded_tokens(batches: list[Batch]) -> int:
    # [1:] matches answer_logits()'s shift. Position 0 is always board,
    # so it never changes the count; it just keeps the two rules the same.
    return sum(sum(row[1:]) for batch in batches for row in batch.loss_mask)
