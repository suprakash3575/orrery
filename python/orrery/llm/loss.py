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

    For example, after reading prompt tokens 5 and 6, the model predicts
    move token 7. After reading 7, it predicts end token 8.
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

    # Pair each state with the NEXT token, before the model has seen that token.
    # The first ":" keeps every row. The second slice selects token positions.
    # In this example from TensorBatch, h1 is the state after reading [5, 6].
    # Each h stands for a whole vector (64 numbers in the tiny model).
    #
    #                  board   separator   move    end    padding
    # input_ids            5           6      7      8          8
    # hidden              h0          h1     h2     h3         h4
    # loss_mask        False       False   True   True      False

    # Drop h4 because the row has no next token for it to predict.
    # states = [h0, h1, h2, h3]
    states = hidden[:, :-1]

    # Skip the first token. Now h0 predicts 6, h1 predicts 7, and so on.
    # targets = [6, 7, 8, 8]
    targets = tensors.input_ids[:, 1:]

    # Skip the first mask entry too, so each flag stays with its target.
    # Grade the move (7) and end token (first 8). Ignore padding (last 8).
    # graded = [False, True, True, False]
    graded = tensors.loss_mask[:, 1:]

    # states[graded] selects h1 and h2, the two states used to predict the answer.
    # The output layer (lm_head) turns each state into one raw score (logit)
    # per possible next token. With 1,000 tokens in the vocabulary, the shape
    # goes from [2, 64] to [2, 1000]. The correct token IDs are [7, 8].
    logits = model.lm_head(states[graded])  # (graded tokens, vocabulary)
    return logits, targets[graded]


def summed_answer_loss(logits: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Return the total penalty and number of graded tokens in this batch."""
    # answer_logits() already filtered out the prompt and padding. In the
    # example above, numel() counts 2 tokens in [7, 8] (the move and its end).
    graded = targets.numel()
    if graded == 0:
        raise ValueError("a batch has no graded tokens")

    # Keep the sum as a tensor so PyTorch can trace it back to the weights.
    loss_sum = F.cross_entropy(logits.float(), targets, reduction="sum")
    return loss_sum, graded


def graded_tokens_count(batches: list[Batch]) -> int:
    """Count the tokens scored in one update using each batch's saved total."""
    return sum(batch.graded_tokens for batch in batches)
