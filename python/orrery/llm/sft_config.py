"""Read an SFT run file and check it before loading expensive model weights."""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, get_type_hints

import torch

from .models import resolve_training_model


@dataclass(frozen=True, kw_only=True)
class RunConfig:
    """Every setting of one training run, as read from its TOML file.

    No field has a default: each file states every setting, so a diff of two
    runs' files shows everything that differs between the runs.
    """

    # A model label from models.py, such as "0.6b", or "tiny" for the test model.
    model: str

    # Path to split-report.json for the training examples.
    train_report: Path

    # Path to split-report.json for the validation examples.
    validation_report: Path

    # Controls the training shuffle and random draws in Python and PyTorch.
    seed: int

    # Number of shuffled examples to sort together by length before forming updates.
    window: int = field(metadata={"min": 1})

    # Maximum number of tokens we process together in one batch, including
    # padding. At 25,000, a batch of 20 rows padded to 1,250 tokens each
    # fills the budget exactly (20 × 1,250 = 25,000).
    token_budget: int = field(metadata={"min": 1})

    # How many real tokens we aim to learn from before changing the model's
    # weights once. Count prompt and answer tokens across batches, excluding
    # padding. At 50,000, two batches of 25,000 real tokens give one update.
    tokens_per_update: int = field(metadata={"min": 1})

    # Number of passes through all training examples.
    epochs: int = field(metadata={"min": 1})

    # Peak learning rate reached after warm-up.
    learning_rate: float

    # Number of updates to reach the peak learning rate. Set to 0 to skip warm-up.
    warmup_updates: int = field(metadata={"min": 0})

    # How strongly AdamW pulls weights toward zero. Set to 0 to disable weight decay.
    weight_decay: float

    # Maximum combined gradient length per update. Zero disables clipping.
    max_grad_norm: float

    # The only supported method, "full", trains every weight.
    method: str

    # Use "bf16" for lower precision or "fp32" for higher precision in tests.
    precision: str

    # Use "cpu", "mps" (Apple GPU) or "cuda" (NVIDIA GPU).
    device: str

    # Maximum tokens in one answer, including the end token.
    answer_cap: int = field(metadata={"min": 1})

    # Number of boards answered together during validation.
    eval_boards_per_call: int = field(metadata={"min": 1})

    # When enabled, timing each phase waits for the device to finish and slows the run.
    timers: bool

    # The folder for this run must not already exist.
    out_dir: Path

    # For short tests, stop after this many updates. Set to 0 for a full run.
    max_updates: int = field(metadata={"min": 0})

    # For short tests, validate only this many examples, evenly spaced through
    # the validation split. Set to 0 to use all examples.
    validation_limit: int = field(metadata={"min": 0})


def _parse_fields(raw: dict[str, Any], path: Path) -> RunConfig:
    """Use RunConfig's annotations for both the required keys and their types."""

    kinds = get_type_hints(RunConfig)
    unknown = raw.keys() - kinds.keys()
    missing = kinds.keys() - raw.keys()
    if unknown or missing:
        raise ValueError(f"{path}: unknown keys {sorted(unknown)}, missing keys {sorted(missing)}")

    # TOML stores paths as strings. Accept whole numbers for float settings
    # too, so weight_decay = 0 and weight_decay = 0.0 mean the same thing.
    # Exact type checks keep True from counting as the integer 1.
    wrong = []
    for name, kind in kinds.items():
        actual = type(raw[name])
        if kind is float and actual is int:
            continue
        expected = str if kind is Path else kind
        if actual is not expected:
            wrong.append(name)
    if wrong:
        raise ValueError(f"{path}: wrong type for {', '.join(sorted(wrong))}")

    # Resolve relative paths beside the file, independent of the working
    # directory. Reject an empty path before it becomes the folder itself.
    values = raw.copy()
    for name, kind in kinds.items():
        value = raw[name]
        if kind is Path:
            if not value.strip():
                raise ValueError(f"{path}: {name} must be a non-empty path")
            values[name] = (path.parent / value).resolve()
        elif kind is float:
            try:
                values[name] = float(value)
            except OverflowError as err:
                raise ValueError(f"{path}: {name} is too large for a float") from err
    return RunConfig(**values)


def _validate_config(cfg: RunConfig, path: Path) -> None:
    """Check settings that have the same meaning on every machine."""

    # torch.manual_seed accepts signed 64-bit integers and also the upper
    # half of the unsigned range. Check before changing any random state.
    if not -(2**63) <= cfg.seed < 2**64:
        raise ValueError(f"{path}: seed must be between {-(2**63)} and {2**64 - 1}")
    for item in fields(cfg):
        minimum = item.metadata.get("min")
        if minimum is None:
            continue
        value = getattr(cfg, item.name)
        if value < minimum:
            requirement = "can't be negative" if minimum == 0 else f"must be at least {minimum}"
            raise ValueError(f"{path}: {item.name} {requirement}, got {value}")

    # A learning rate of 0 trains nothing; inf or nan (TOML allows both)
    # ruins the weights at the first update.
    if not (math.isfinite(cfg.learning_rate) and cfg.learning_rate > 0):
        raise ValueError(f"{path}: learning_rate must be a finite number above 0, not {cfg.learning_rate}")
    if not (math.isfinite(cfg.weight_decay) and cfg.weight_decay >= 0):
        raise ValueError(f"{path}: weight_decay must be a finite number, 0 or above, not {cfg.weight_decay}")
    if not (math.isfinite(cfg.max_grad_norm) and cfg.max_grad_norm >= 0):
        raise ValueError(
            f"{path}: max_grad_norm must be a finite number, 0 or above, not {cfg.max_grad_norm}"
        )
    if cfg.method != "full":
        raise ValueError(f"{path}: method {cfg.method!r} isn't supported yet; use 'full'")
    if cfg.precision not in ("bf16", "fp32"):
        raise ValueError(f"{path}: precision must be 'bf16' or 'fp32', not {cfg.precision!r}")
    if cfg.device not in ("cpu", "mps", "cuda"):
        raise ValueError(f"{path}: unknown device {cfg.device!r}, expected 'cpu', 'mps' or 'cuda'")
    try:
        resolve_training_model(cfg.model)
    except ValueError as err:
        raise ValueError(f"{path}: {err}") from err


def device_available(device: str) -> bool:
    """Say whether this machine can run on the named device."""

    if device == "cpu":
        return True
    if device == "mps":
        return torch.backends.mps.is_available()
    if device == "cuda":
        return torch.cuda.is_available()
    return False  # an unknown name


def parse_config(data: bytes, path: Path) -> RunConfig:
    """Read settings for inspection, even on a machine without the requested GPU."""

    raw = tomllib.loads(data.decode("utf-8"))
    cfg = _parse_fields(raw, path)
    _validate_config(cfg, path)
    return cfg


def load_config(path: Path) -> tuple[RunConfig, bytes]:
    """Return the run's settings, and the exact bytes they were read from.

    A mistake in the file raises ValueError naming the field. This runs
    before anything slow loads, so a typo costs a second, not minutes.

    The file is read once. The caller can hash the returned bytes to record
    exactly the settings used, even if the file is edited during the run.
    """

    data = path.read_bytes()
    cfg = parse_config(data, path)
    if not device_available(cfg.device):
        raise ValueError(f"{path}: device {cfg.device!r} isn't available on this machine")
    return cfg, data
