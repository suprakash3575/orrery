"""Train a language model to copy the teacher's moves (SFT).

SFT, supervised fine-tuning, shows a pretrained model many worked examples
and nudges its weights towards the right answers. Here an example is a board
and the move the teacher played on it.

This file holds the pieces of one training run:

    load_config()      reads and checks the TOML file that describes the run
    seed_everything()  makes random draws repeat from run to run
    to_tensors()       turns a batch of plain lists into tensors
    answer_logits()    runs the model, scoring only the tokens it is graded on

Loading the model itself is in models.py.
"""

from __future__ import annotations

import math
import random
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import torch

from .data import Batch
from .models import TINY_MODEL, Models


@dataclass(frozen=True)
class RunConfig:
    """Every setting of one training run, as read from its TOML file.

    No field has a default: each file states every setting, so a diff of two
    runs' files shows everything that differs between the runs.
    """

    model: str  # a pin label from models.py, such as "0.6b", or "tiny" for the test stand-in
    train_report: Path  # the train split's split-report.json
    validation_report: Path  # the validation split's split-report.json
    seed: int  # fixes the shuffle, the updates and every torch random draw
    token_budget: int  # most tokens in one padded batch: longest row × rows
    tokens_per_update: int  # real tokens (no padding) the optimizer sees per update
    epochs: int  # how many times the run goes through every training example
    learning_rate: float  # how far each update moves the weights: the peak, reached after warm-up
    warmup_updates: int  # updates spent rising to the peak learning rate; 0 means no warm-up
    weight_decay: float  # AdamW's pull of each weight towards 0; 0 means none
    method: str  # "full" trains every weight; the only method for now
    precision: str  # "bf16" runs the arithmetic in bf16; "fp32" is exact, for tests
    device: str  # "cpu", "mps" (Apple GPU) or "cuda" (NVIDIA GPU)
    answer_cap: int  # most tokens one answer may have, its end token included
    eval_boards_per_call: int  # boards answered together in validation
    timers: bool  # True waits for the device to time each phase; slower
    out_dir: Path  # the run's folder; must not exist yet
    # Limits for short test runs only. A real run sets both to 0, or its
    # numbers won't compare with the other runs'.
    max_updates: int  # stop training after this many updates; 0 means no limit
    validation_limit: int  # validate on the first N examples only; 0 means all


# _KINDS is the TOML type each field must have. A dataclass doesn't check the
# types of its values, so without this `epochs = true` would get through and
# count as 1. The paths are strings here because TOML has no path type.
_KINDS: dict[str, type] = {
    "model": str,
    "train_report": str,
    "validation_report": str,
    "seed": int,
    "token_budget": int,
    "tokens_per_update": int,
    "epochs": int,
    "learning_rate": float,
    "warmup_updates": int,
    "weight_decay": float,
    "method": str,
    "precision": str,
    "device": str,
    "answer_cap": int,
    "eval_boards_per_call": int,
    "timers": bool,
    "out_dir": str,
    "max_updates": int,
    "validation_limit": int,
}
# Fails at import if a field is added to RunConfig but not to _KINDS.
assert _KINDS.keys() == {field.name for field in fields(RunConfig)}

_PATH_FIELDS = ("train_report", "validation_report", "out_dir")
_AT_LEAST_ONE = ("token_budget", "tokens_per_update", "epochs", "answer_cap", "eval_boards_per_call")
_AT_LEAST_ZERO = ("warmup_updates", "max_updates", "validation_limit")


def _has_kind(value: object, kind: type) -> bool:
    """Say whether a value read from TOML has the type its field needs."""

    if kind is float:
        # TOML reads 0 as a whole number, which is fine where a float is meant.
        return type(value) in (int, float)
    # type(), not isinstance(): Python counts True as the number 1, so
    # isinstance(True, int) is True and would let `epochs = true` through.
    return type(value) is kind


def device_available(device: str) -> bool:
    """Say whether this machine can run on the named device."""

    if device == "cpu":
        return True
    if device == "mps":
        return torch.backends.mps.is_available()
    if device == "cuda":
        return torch.cuda.is_available()
    return False  # an unknown name


def load_config(path: Path) -> tuple[RunConfig, bytes]:
    """Return the run's settings, and the exact bytes they were read from.

    A mistake in the file raises ValueError naming the field. This runs
    before anything slow loads, so a typo costs a second, not minutes.

    The file is read once. The caller can hash the returned bytes to record
    exactly the settings used, even if the file is edited during the run.
    """

    data = path.read_bytes()
    raw = tomllib.loads(data.decode("utf-8"))

    # Names first, then types, then values: each stage relies on the one
    # before, e.g. comparing a number with 1 needs it to be a number.
    unknown, missing = raw.keys() - _KINDS.keys(), _KINDS.keys() - raw.keys()
    if unknown or missing:
        raise ValueError(f"{path}: unknown keys {sorted(unknown)}, missing keys {sorted(missing)}")
    wrong = [name for name, kind in _KINDS.items() if not _has_kind(raw[name], kind)]
    if wrong:
        raise ValueError(f"{path}: wrong type for {', '.join(sorted(wrong))}")

    # Paths are read from the file's own folder, so a run works from any
    # working directory. An absolute path stays as it is.
    for name in _PATH_FIELDS:
        raw[name] = (path.parent / raw[name]).resolve()
    for name in ("learning_rate", "weight_decay"):
        raw[name] = float(raw[name])
    cfg = RunConfig(**raw)

    for name in _AT_LEAST_ONE:
        if getattr(cfg, name) < 1:
            raise ValueError(f"{path}: {name} must be at least 1, not {getattr(cfg, name)}")
    for name in _AT_LEAST_ZERO:
        if getattr(cfg, name) < 0:
            raise ValueError(f"{path}: {name} can't be negative, but is {getattr(cfg, name)}")
    # A learning rate of 0 trains nothing; inf or nan (TOML allows both)
    # ruins the weights at the first update.
    if not (math.isfinite(cfg.learning_rate) and cfg.learning_rate > 0):
        raise ValueError(f"{path}: learning_rate must be a finite number above 0, not {cfg.learning_rate}")
    if not (math.isfinite(cfg.weight_decay) and cfg.weight_decay >= 0):
        raise ValueError(f"{path}: weight_decay must be a finite number, 0 or above, not {cfg.weight_decay}")
    if cfg.method != "full":
        raise ValueError(f"{path}: method {cfg.method!r} isn't supported yet; use 'full'")
    if cfg.precision not in ("bf16", "fp32"):
        raise ValueError(f"{path}: precision must be 'bf16' or 'fp32', not {cfg.precision!r}")
    if cfg.model != TINY_MODEL:
        try:
            Models.get(cfg.model)
        except KeyError as err:
            raise ValueError(f"{path}: {err.args[0]}") from None
    if not device_available(cfg.device):
        raise ValueError(f"{path}: device {cfg.device!r} isn't available on this machine")
    return cfg, data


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


def to_tensors(batch: Batch, device: str) -> dict[str, torch.Tensor]:
    """Copy a batch's plain lists onto the device as (rows, columns) tensors."""

    def tensor(rows: list[list[int]]) -> torch.Tensor:
        return torch.tensor(rows, dtype=torch.long, device=device)

    return {
        "input_ids": tensor(batch.input_ids),
        "attention_mask": tensor(batch.attention_mask),
        "loss_mask": tensor(batch.loss_mask),
    }


def answer_logits(model: Any, tensors: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the logits for the graded tokens only, and the tokens they should predict.

    A logit is the model's raw score for one word of its vocabulary. Qwen3
    knows about 150,000 words, so scoring every position of a long board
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
        input_ids=tensors["input_ids"],
        attention_mask=tensors["attention_mask"],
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
    targets = tensors["input_ids"][:, 1:]
    graded = tensors["loss_mask"][:, 1:].bool()

    # Indexing with a true/false mask keeps the graded positions only and
    # joins the rows: (graded tokens, hidden size).
    logits = model.lm_head(states[graded])  # (graded tokens, vocabulary)
    return logits, targets[graded]
