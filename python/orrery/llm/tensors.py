"""Copy a padded batch of Python lists to PyTorch tensors on one device."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .data import Batch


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
