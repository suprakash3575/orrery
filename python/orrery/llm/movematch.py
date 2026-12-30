"""How often can the model reproduce the Go teacher's move on its own?

Suppose the teacher holds on three boards and launches on the fourth.
A model that always writes "hold" gets 3 of 4 moves right (75%). Looking
only at boards where the teacher launched gives 0 of 1 (0%). We report
both scores so frequent holds can't hide missed launches.
"""

import logging
from dataclasses import dataclass
from math import ceil
from typing import Any

from .data import Example
from .generate import Answer, generate_moves

logger = logging.getLogger(__name__)

HOLD = "hold"  # textplay.HoldText in Go


@dataclass(frozen=True, kw_only=True)
class MoveMatchResult:
    """How many of the teacher's moves the model copied exactly.

    Each board has one move, so every field counts moves. A move that
    launches several fleets still counts once. For example, with four boards:

        Board   Teacher   Model    Match   Teacher launched
        A       hold      hold     yes     no
        B       hold      hold     yes     no
        C       2>5 4     2>5 4    yes     yes
        D       3>7 10    hold     no      yes
    """

    # Every move the model was asked for: A, B, C and D = 4. A move still
    # counts if the model ran out of tokens before finishing it.
    total_moves: int

    # Moves where the model wrote exactly what the teacher wrote: A, B and C = 3.
    matched_moves: int

    # Moves where the teacher launched at least one fleet: C and D = 2.
    # The model's own answer makes no difference here.
    teacher_launch_moves: int

    # Of those launch moves, the ones the model matched: only C = 1. On D
    # it held instead. Copying just some of a move's launches is not a match.
    matched_teacher_launch_moves: int

    @property
    def overall_match_rate(self) -> float:
        return self.matched_moves / self.total_moves

    @property
    def launch_match_rate(self) -> float | None:
        # If the teacher always held, we'd be dividing 0 by 0. None tells
        # the caller there were no launches to score. A score of 0% means
        # the teacher did launch and the model missed every such move.
        if self.teacher_launch_moves == 0:
            return None
        return self.matched_teacher_launch_moves / self.teacher_launch_moves


def is_match(answer: Answer, move: str) -> bool:
    """Did the model finish the move and write exactly what the teacher wrote?"""
    # If the teacher wrote "hold", the model must write "hold" and then
    # produce the end token to show it's finished. Running out of tokens
    # after "hold" leaves the answer incomplete. Even one extra space
    # before the end token makes the text different.
    return answer.stopped and answer.text == move


def count_matches(examples: list[Example], answers: list[Answer]) -> MoveMatchResult:
    """Count how often the model copied the teacher's move exactly.

    Keep one count for all boards and a second count for just the boards
    where the teacher launched at least one fleet.

    Supply one answer per example, in the same order. Each board counts
    once. A match requires the model to write the teacher's move exactly,
    including spaces, and finish with the end token.

    The returned MoveMatchResult keeps both counts and totals. For example, if
    the teacher plays "hold" and then "2>5 4" and the model finishes both
    moves with "hold", it scores 1 of 2 overall and 0 of 1 on launches.
    If the teacher always holds, launch_match_rate is None.

    Raises ValueError if examples is empty or the lists differ in length.
    """
    if not examples:
        raise ValueError("move match needs at least one example")

    # A missing answer must be reported. Ordinary zip would stop at the
    # shorter list and silently leave some boards out of the comparison.
    matched_moves = matched_teacher_launch_moves = teacher_launch_moves = 0
    for example, answer in zip(examples, answers, strict=True):
        hit = is_match(answer, example.move)
        matched_moves += hit  # Python adds 1 for True and 0 for False.
        # Use the teacher's move to decide which boards count here.
        # If the model holds instead of launching, that miss still counts.
        if example.move != HOLD:
            teacher_launch_moves += 1
            matched_teacher_launch_moves += hit
    return MoveMatchResult(
        matched_moves=matched_moves,
        total_moves=len(examples),
        matched_teacher_launch_moves=matched_teacher_launch_moves,
        teacher_launch_moves=teacher_launch_moves,
    )


def evaluate_move_match(
    model: Any, tokenizer: Any, examples: list[Example], cap: int, boards_per_call: int
) -> MoveMatchResult:
    """Measure how often the model writes the teacher's exact move from the board alone.

    During validation, generate_moves() sees up to boards_per_call boards
    at a time. Only count_matches() sees the teacher's moves. A match
    requires the same text, including spaces, and an end token within
    the cap. Scoring leaves the model's weights unchanged.

    With boards_per_call=2, the model sees A and B together, then C and D.
    Suppose it finishes all four answers within the cap.

        Board   Teacher   Model    Match
        A       hold      hold     yes
        B       2>5 4     2>5 4    yes
        C       hold      hold     yes
        D       3>7 10    hold     no

    The returned MoveMatchResult gives an overall_match_rate of 3/4 (75%).
    The teacher launched on B and D. The model copied only B, so its
    launch_match_rate is 1/2 (50%). This score makes missed launches
    easier to spot when most moves are holds. If the teacher never
    launched, launch_match_rate is None.
    """

    if boards_per_call < 1:
        raise ValueError("boards_per_call must be positive")
    # A generation batch holds the examples for one call to generate_moves().
    # Fewer boards per call use less memory. With two boards per call, we
    # send [A, B], [C, D], then [E] so answers stay in teacher move order.
    answers: list[Answer] = []
    # Show each group on small runs, but keep long runs to about ten progress lines.
    report_every = max(1, ceil(len(examples) / (10 * boards_per_call)))
    for group, start in enumerate(range(0, len(examples), boards_per_call), start=1):
        validation_batch = examples[start : start + boards_per_call]
        answers += generate_moves(model, tokenizer, [e.board for e in validation_batch], cap)
        if group % report_every == 0 or len(answers) == len(examples):
            logger.info("Generated validation moves for %d/%d boards", len(answers), len(examples))

    return count_matches(examples, answers)
