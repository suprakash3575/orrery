"""Train on the teacher's moves, validate after each epoch and return the best result."""

from __future__ import annotations

import hashlib
import logging
import platform
import subprocess
from dataclasses import asdict, dataclass
from time import perf_counter
from typing import TYPE_CHECKING, Any

import torch

from orrery.paths import REPOSITORY_ROOT

from ..adamw import count_updates, make_optimizer, make_scheduler
from ..data import CheckedSplit, Example, SplitRefused, epoch_updates, load_examples, read_checked_split
from ..models import load_for_training, resolve_training_model
from ..movematch import MoveMatchResult
from ..sequence import PROMPT_VERSION
from ..sft import seed_everything
from ..sft_config import RunConfig
from ..timers import Timers
from ..tokenizer import TOKENIZER_REPO, TOKENIZER_REVISION, load_tokenizer
from ..train import train_one_update
from ..validation import EpochResult, ValidationData, best_epoch, evaluate
from .run_result_writer import RunResultWriter

if TYPE_CHECKING:
    from transformers import Qwen3ForCausalLM

logger = logging.getLogger(__name__)


def spread_sample(examples: list[Example], limit: int) -> list[Example]:
    """Pick limit examples evenly spaced through the list. Zero keeps them all.

    The file holds one lineup after another, and each lineup's games in
    order. The first 16 of 2,400 boards can therefore all come from one game.
    Stepping 2,400 / 16 = 150 boards at a time picks positions 0, 150,
    300, ..., 2,250, which reach every part of the file. The same
    list and limit always give the same boards.
    """
    if limit == 0 or limit >= len(examples):
        return examples
    # i counts the picks: 0, 1, 2, ... up to limit - 1. Each pick moves
    # len(examples) / limit places along the list, and // rounds down to a
    # whole position. For example, 5 picks from 12 examples move 2.4 places:
    #   i                0    1    2    3    4
    #   i × 12 / 5       0  2.4  4.8  7.2  9.6
    #   index used       0    2    4    7    9
    # Multiply before dividing. Rounding the step first (12 // 5 = 2) would
    # pick 0, 2, 4, 6, 8 and leave a bigger gap at the end of the list.
    return [examples[i * len(examples) // limit] for i in range(limit)]


def pre_run_validation(train: list[Example], val: list[Example], total_updates: int, cfg: RunConfig) -> None:
    """Catch unusable data and schedules before loading the model's weights."""
    if not train:
        raise ValueError("the train split has no examples")
    if not val:
        raise ValueError("the validation split has no examples")
    if total_updates < 1:
        raise ValueError("the run has no updates")
    # A limit of 3 updates with 2 warm-up steps leaves one step after warm-up.
    if cfg.warmup_updates >= total_updates:
        raise ValueError(
            f"warmup_updates is {cfg.warmup_updates}, but the run has only {total_updates} updates. "
            "Leave at least one update after warm-up."
        )
    longest = max(example.length for example in train)
    if longest > cfg.token_budget:
        raise ValueError(
            f"the longest training example needs {longest:,} tokens, over token_budget {cfg.token_budget:,}"
        )


@dataclass(frozen=True, kw_only=True)
class DeviceInfo:
    """The training device selected in the config and the chip that ran it."""

    backend: str  # cpu, mps or cuda
    name: str  # Hardware name, for example Apple M5.


@dataclass(frozen=True, kw_only=True)
class CudaDeviceInfo(DeviceInfo):
    """Only NVIDIA devices add these two versions to the manifest."""

    cuda: str | None  # CUDA version used to build PyTorch.
    driver: str | None  # Unknown if nvidia-smi cannot report the driver version.


def _hardware_value(*command: str) -> str | None:
    """A missing or unresponsive hardware utility should never block training."""
    try:
        output = subprocess.check_output(command, text=True, stderr=subprocess.DEVNULL, timeout=5)
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None
    # nvidia-smi reports the same driver once per GPU. An empty reply
    # means the version is unknown.
    return output.strip().partition("\n")[0] or None


def describe_device(device: str) -> DeviceInfo:
    """Record which chip ran the training so timings can be compared later."""
    if device == "cuda":
        driver = _hardware_value("nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader")
        return CudaDeviceInfo(
            backend=device, name=torch.cuda.get_device_name(), cuda=torch.version.cuda, driver=driver
        )

    if platform.system() == "Darwin":
        # If macOS blocks the chip name lookup, record the architecture (e.g. arm64).
        chip = _hardware_value("sysctl", "-n", "machdep.cpu.brand_string") or platform.machine()
    else:
        chip = platform.processor() or platform.machine()
    return DeviceInfo(backend=device, name=chip)


def _git_output(*args: str) -> str | None:
    """Return Git's answer when available, or None when we cannot check."""
    # A training host may have only a copy of the source. Avoid picking up
    # an unrelated repository from a parent directory in that case.
    if not (REPOSITORY_ROOT / ".git").exists():
        return None
    try:
        result = subprocess.run(
            ["git", *args], cwd=REPOSITORY_ROOT, capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def describe_git() -> dict[str, object]:
    """Record which code ran. A value is None (JSON null) when Git can't tell us."""
    # Notes and other untracked files don't affect training, so they must not
    # mark the run as changed. A new module under python/orrery can affect it,
    # so list those files by name. For example, with an untracked notes.md
    # and an untracked python/orrery/new_loss.py:
    #   uncommitted_changes      False
    #   untracked_source_files   ["python/orrery/new_loss.py"]
    status = _git_output("status", "--porcelain", "--untracked-files=no")
    untracked = _git_output("ls-files", "--others", "--exclude-standard", "--", "python/orrery")
    return {
        "commit": _git_output("rev-parse", "HEAD"),
        # An empty status means clean. A missing status means unknown.
        "uncommitted_changes": bool(status) if status is not None else None,
        "untracked_source_files": untracked.splitlines() if untracked is not None else None,
    }


def build_manifest(
    cfg: RunConfig,
    config_bytes: bytes,
    train_split: CheckedSplit,
    val_split: CheckedSplit,
    startup_seconds: dict[str, float],
    planned_updates: int,
) -> dict[str, object]:
    """Record the exact inputs and software used to start this run."""
    import transformers

    pin = resolve_training_model(cfg.model)
    splits = (train_split, val_split)

    return {
        **describe_git(),
        "config": config_bytes.decode("utf-8"),
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "split_reports": {split.split: split.report_sha256 for split in splits},
        # Both splits can contain a run called v2. Keep train/v2 and
        # validation/v2 separate and hash the bytes we actually loaded.
        "examples_sha256": {
            f"{split.split}/{run.name}": hashlib.sha256(run.examples_bytes).hexdigest()
            for split in splits
            for run in split.runs
        },
        "model": cfg.model if pin is None else asdict(pin),
        "tokenizer": {"repo": TOKENIZER_REPO, "revision": TOKENIZER_REVISION},
        "prompt_version": PROMPT_VERSION,
        "precision": cfg.precision,
        "device": asdict(describe_device(cfg.device)),
        "platform": platform.platform(),
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        },
        "seed": cfg.seed,
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "startup_seconds": startup_seconds,
        # updates.csv has this many rows once training finishes.
        "planned_updates": planned_updates,
    }


@dataclass(frozen=True, kw_only=True)
class PreparedRun:
    """Everything train() needs, checked and loaded by prepare()."""

    cfg: RunConfig
    manifest: dict[str, object]  # Describes the inputs and code. Saved once the folder is claimed.
    model: Qwen3ForCausalLM  # On the training device. train() changes its weights.
    tokenizer: Any
    pad_id: int  # Token ID that fills the empty space in shorter rows.
    training_examples: list[Example]
    validation_data: ValidationData  # The same boards score the model before training and every epoch.
    total_updates: int  # Weight changes in the whole run, after applying max_updates.
    starting_loss: float  # Validation loss before the first weight change.
    starting_matches: MoveMatchResult  # Moves already matched before the first weight change.


def prepare(cfg: RunConfig, config_bytes: bytes) -> PreparedRun:
    """Check the inputs, load the model and score it once. Write nothing.

    Every step that can refuse the run belongs here. For example, a run
    refused for warmup_updates = 5 can be retried with 2 and the same
    out_dir, because the output folder doesn't exist yet.
    """
    # Refuse a used folder now, before spending time on loading.
    if cfg.out_dir.exists():
        raise FileExistsError(f"{cfg.out_dir} already exists; choose a new out_dir")

    logger.info("Checking training and validation reports...")
    start = perf_counter()
    train_split = read_checked_split(cfg.train_report, expected="train")
    val_split = read_checked_split(cfg.validation_report, expected="validation")
    report_seconds = perf_counter() - start

    seed_everything(cfg.seed)
    start = perf_counter()
    logger.info("Loading tokenizer...")
    tokenizer = load_tokenizer()
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    logger.info("Converting boards and teacher moves to tokens...")
    training_examples = load_examples(train_split, tokenizer)
    validation_examples = spread_sample(load_examples(val_split, tokenizer), cfg.validation_limit)
    load_seconds = report_seconds + (perf_counter() - start)
    logger.info(
        "Planning updates for %d training examples and %d validation boards...",
        len(training_examples),
        len(validation_examples),
    )

    # Each group of training examples changes the model's weights once.
    # Count those updates so the scheduler can plan the learning rate
    # for the whole run. Using the same seed recreates the same groups
    # when training starts.
    #
    # For example, if one epoch contains 263 updates but max_updates
    # is 3, the scheduler only needs to plan for 3 updates.
    start_seconds = perf_counter()
    total_updates = count_updates(training_examples, cfg)
    plan_seconds = perf_counter() - start_seconds

    # A ValueError from these checks means the settings or data need fixing.
    # Say so with SplitRefused, because the command line shows a traceback for
    # any other ValueError. One raised later, during training, is a bug.
    try:
        pre_run_validation(training_examples, validation_examples, total_updates, cfg)
        data = ValidationData(validation_examples, pad_id, cfg)
    except ValueError as err:
        raise SplitRefused(str(err)) from err
    startup_timings = {"load_and_tokenize": load_seconds, "plan_updates": plan_seconds}
    # Describe the code and inputs now. Loading the weights can take minutes,
    # and a commit made meanwhile would not be the code this run uses.
    manifest = build_manifest(cfg, config_bytes, train_split, val_split, startup_timings, total_updates)

    logger.info("Loading %s on %s for %d updates...", cfg.model, cfg.device, total_updates)
    model = load_for_training(cfg.model, len(tokenizer), cfg.seed, cfg.device)

    # Run the whole validation once now. A mistake in it then stops the run in
    # minutes, not after a first epoch of training that would be lost.
    #
    # It also gives a starting score. If the model matches 30% of moves now
    # and 45% after epoch 1, training added 15 percentage points.
    #
    # AdamW has not reserved its memory yet, so validation has more room here
    # than after an epoch. Passing makes a later out-of-memory error less
    # likely but can't rule it out.
    logger.info("Before training | Validating on %d boards...", len(validation_examples))
    loss, matches = evaluate(model, tokenizer, data, where="before training")
    logger.info(
        "Before training | Validation loss %.4f | Matched %d/%d moves",
        loss,
        matches.matched_moves,
        matches.total_moves,
    )

    return PreparedRun(
        cfg=cfg,
        manifest=manifest,
        model=model,
        tokenizer=tokenizer,
        pad_id=pad_id,
        training_examples=training_examples,
        validation_data=data,
        total_updates=total_updates,
        starting_loss=loss,
        starting_matches=matches,
    )


def train(prepared: PreparedRun) -> EpochResult:
    """Claim the output folder, train, and return the best epoch.

    Validate after every epoch. If a later step fails, the folder keeps the
    records of the work already completed.
    """
    cfg = prepared.cfg
    model = prepared.model
    total_updates = prepared.total_updates

    # Another run may have claimed the folder while we were loading. The writer
    # creates it in one step, so only one of the two runs can continue.
    with RunResultWriter(cfg.out_dir, cfg.timers) as writer:
        logger.info("Writing results to %s", cfg.out_dir)
        writer.write_manifest(prepared.manifest)
        writer.write_starting_score(prepared.starting_loss, prepared.starting_matches)
        optimizer = make_optimizer(model, cfg)
        scheduler = make_scheduler(optimizer, cfg, total_updates)
        timer = Timers(cfg.device, enabled=cfg.timers)

        results: list[EpochResult] = []
        curr_update = 0
        for epoch_index in range(cfg.epochs):
            # The first shuffle uses seed + 0. Reports call this epoch 1.
            epoch = epoch_index + 1
            logger.info("Epoch %d/%d | Starting training", epoch, cfg.epochs)
            # Count tokens per epoch, but keep counting weight updates across epochs.
            real_tokens = 0
            # Wait for earlier device work to finish before timing this epoch.
            timer.synchronize()
            start_secs = perf_counter()

            # Each group changes the weights once, even if it spans several batches.
            for group in epoch_updates(
                prepared.training_examples, cfg.tokens_per_update, cfg.seed, epoch_index, cfg.window
            ):
                result = train_one_update(
                    model,
                    optimizer,
                    scheduler,
                    group,
                    prepared.pad_id,
                    cfg,
                    timer,
                    # Give both numbers: the CSV counts from 0, the terminal from 1.
                    where=f"epoch {epoch}, update {curr_update} (number {curr_update + 1} of {total_updates})",
                )
                # Log the first update as 0, then count it as one completed update.
                writer.write_training_update(epoch, curr_update, result)
                real_tokens += result.real_tokens
                curr_update += 1
                logger.info(
                    "Epoch %d/%d | Completed %d/%d updates | Loss %.4f | Learning rate %.6g | %d tokens",
                    epoch,
                    cfg.epochs,
                    curr_update,
                    total_updates,
                    result.loss,
                    result.learning_rate,
                    result.real_tokens,
                )
                # Stop training at the limit, but still validate this partial epoch.
                if curr_update == total_updates:
                    break

            # Include the last GPU operations in training time and exclude validation.
            timer.synchronize()
            train_seconds = perf_counter() - start_secs

            # Score the model on the same validation boards after every epoch.
            logger.info(
                "Epoch %d/%d | Validating on %d boards...",
                epoch,
                cfg.epochs,
                prepared.starting_matches.total_moves,
            )
            loss, matches = evaluate(
                model, prepared.tokenizer, prepared.validation_data, where=f"epoch {epoch}"
            )
            current = EpochResult(
                epoch=epoch,
                validation_loss=loss,
                move_match_results=matches,
                train_seconds=train_seconds,
                real_tokens=real_tokens,
            )
            # Record every epoch in epochs.csv. An earlier epoch can still lead in best.json.
            results.append(current)
            best = best_epoch(results)
            writer.write_epoch(current)
            # The model holds this epoch's weights. Save them only if this epoch
            # leads, or a worse epoch would replace the best weights.
            if best.epoch == epoch:
                writer.write_best_epoch(best, model)
            logger.info(
                "Epoch %d/%d | Validation loss %.4f | Matched %d/%d moves | Best epoch %d",
                epoch,
                cfg.epochs,
                loss,
                matches.matched_moves,
                matches.total_moves,
                best.epoch,
            )
            # Once the final scores are saved, skip any remaining epochs.
            if curr_update == total_updates:
                return best

        raise RuntimeError(f"planned {total_updates} updates but completed {curr_update}")


def run(cfg: RunConfig, config_bytes: bytes) -> EpochResult:
    """Run one configuration from start to finish and return its best epoch."""
    return train(prepare(cfg, config_bytes))
