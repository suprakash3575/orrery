"""Keep one training run's settings, progress, best score and best weights together."""

from __future__ import annotations

import csv
import shutil
from contextlib import ExitStack, suppress
from dataclasses import asdict
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Self, TextIO

from orrery.jsonio import write_json_atomic

from ..timers import Timers

if TYPE_CHECKING:
    from transformers import Qwen3ForCausalLM

    from ..movematch import MoveMatchResult
    from ..train import UpdateResult
    from ..validation import EpochResult


class RunResultWriter:
    """Claim a fresh folder and keep the CSV files open for the duration of the run."""

    def __init__(self, out_dir: Path, timers: bool) -> None:
        self.out_dir = out_dir
        self.timers = timers

    def __enter__(self) -> Self:
        # Creating the directory claims it in one step. Two runs starting
        # together cannot both get permission to write the same results.
        self.out_dir.mkdir(parents=True, exist_ok=False)
        # best.json appears after the first epoch, so it can't show that the
        # run finished. If the process is killed, this stays "running".
        self._write_status("running")

        # If opening the third file fails, the stack closes the first two.
        # After all three open, keep them until the run finishes or fails.
        with ExitStack() as files:
            self._updates = self._open(
                files,
                "updates.csv",
                (
                    "epoch",
                    "update",
                    "learning_rate",
                    "loss",
                    "grad_norm",
                    "real_tokens",
                    "padding_tokens",
                    "graded_tokens",
                ),
            )
            self._timings = self._open(files, "timings.csv", ("update", *Timers.PHASES))
            self._epochs = self._open(
                files,
                "epochs.csv",
                (
                    "epoch",
                    "validation_loss",
                    "move_match_rate",
                    "teacher_launch_move_match_rate",
                    "examples",
                    "launch_examples",
                    "train_seconds",
                    "real_tokens_per_second",
                ),
            )
            self._files = files.pop_all()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        # Close the CSV files first, so "completed" means every row is saved.
        self._files.close()
        if exc_type is None:
            self._write_status("completed")
            return
        # A full disk can stop this write too. Let the original error through
        # instead. The status then stays "running", which still means unfinished.
        with suppress(OSError):
            self._write_status("failed", error=f"{exc_type.__name__}: {exc}")

    def _write_status(self, state: str, error: str | None = None) -> None:
        write_json_atomic(self.out_dir / "status.json", {"state": state, "error": error})

    def _open(self, files: ExitStack, name: str, columns: tuple[str, ...]) -> TextIO:
        output = files.enter_context((self.out_dir / name).open("x", encoding="utf-8", newline=""))
        self._row(output, *columns)
        return output

    @staticmethod
    def _row(output: TextIO, *values: object) -> None:
        csv.writer(output).writerow(values)
        output.flush()  # Make completed rows visible while training is still running.

    def write_training_update(self, epoch: int, update: int, result: UpdateResult) -> None:
        self._row(
            self._updates,
            epoch,
            update,
            result.learning_rate,
            result.loss,
            result.grad_norm,
            result.real_tokens,
            result.padding_tokens,
            result.graded_tokens,
        )
        if self.timers:
            self._row(self._timings, update, *(result.seconds[phase] for phase in Timers.PHASES))

    def write_starting_score(self, validation_loss: float, matches: MoveMatchResult) -> None:
        """Record the score before training as epoch 0, the first row of epochs.csv."""
        # Nothing has been trained yet, so both training speed cells stay empty.
        self._write_scores(0, validation_loss, matches, None, None)

    def write_epoch(self, result: EpochResult) -> None:
        self._write_scores(
            result.epoch,
            result.validation_loss,
            result.move_match_results,
            result.train_seconds,
            result.real_tokens / result.train_seconds,
        )

    def _write_scores(
        self,
        epoch: int,
        validation_loss: float,
        matches: MoveMatchResult,
        train_seconds: float | None,
        tokens_per_second: float | None,
    ) -> None:
        # A missing launch rate becomes an empty CSV cell. A zero means
        # there were launch turns and the model missed every one.
        self._row(
            self._epochs,
            epoch,
            validation_loss,
            matches.overall_match_rate,
            matches.launch_match_rate,
            matches.total_moves,
            matches.teacher_launch_moves,
            train_seconds,
            tokens_per_second,
        )

    def write_manifest(self, manifest: dict[str, object]) -> None:
        write_json_atomic(self.out_dir / "manifest.json", manifest)

    def save_weights(self, epoch: int, model: Qwen3ForCausalLM) -> Path:
        """Save the model's weights and settings, and return their folder.

        This is enough to play or test the model. AdamW's running averages
        are left out, so a stopped run can't be resumed from this folder.
        """
        folder = self.out_dir / "weights" / f"epoch-{epoch}"

        # The 0.6B model takes about 2.4 GB, and the run could stop halfway
        # through writing it. Write under a temporary name, then rename once
        # every file is written. A stopped save leaves only "epoch-2.partial",
        # so a folder called "epoch-2" always has all its files.
        partial = folder.with_name(f"{folder.name}.partial")
        partial.mkdir(parents=True)
        model.save_pretrained(partial)
        partial.rename(folder)
        return folder

    def write_best_epoch(self, best: EpochResult, model: Qwen3ForCausalLM) -> None:
        """Save the new best epoch's weights and scores, then drop the previous best.

        Call this only when the epoch that just finished is the best so far,
        because model must still hold that epoch's weights.

        The order keeps best.json pointing at a complete model even if the
        run stops partway. When epoch 2 beats epoch 1:
            1. Save weights/epoch-2.      best.json still names epoch 1.
            2. Replace best.json.         It now names epoch 2.
            3. Delete weights/epoch-1.    Nothing names it any more.
        The disk needs room for two copies between steps 1 and 3.
        """
        folder = self.save_weights(best.epoch, model)

        # Replace the whole record together so readers never see half a score.
        matches = best.move_match_results
        write_json_atomic(
            self.out_dir / "best.json",
            {
                "epoch": best.epoch,
                # Relative to this file's folder, for example "weights/epoch-2",
                # so it still works after the run is copied to another machine.
                "weights": folder.relative_to(self.out_dir).as_posix(),
                "validation_loss": best.validation_loss,
                **asdict(matches),
                # Use the same names as the columns in epochs.csv, so a script
                # can read either file. The first score covers every board. The
                # second covers only boards where the teacher launched, and is
                # null if there were none. For example, copying all 10 holds
                # but none of 6 launches scores 10/16 = 0.625, then 0/6 = 0.0.
                "move_match_rate": matches.overall_match_rate,
                "teacher_launch_move_match_rate": matches.launch_match_rate,
            },
        )

        for old in folder.parent.iterdir():
            # Skip plain files, such as the .DS_Store that macOS adds.
            if old.is_dir() and old != folder:
                shutil.rmtree(old)
