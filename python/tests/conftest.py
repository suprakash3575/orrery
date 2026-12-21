"""Shared test setup that would otherwise be repeated across integration files."""

from __future__ import annotations

import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import pytest

from orrery.env_client import (
    END_ONGOING,
    REPOSITORY_ROOT,
    SCHEDULE_TRAIN_V2,
    EnvClient,
    Episode,
    SlotAction,
)
from orrery.evaluation_context import configure_cuda_workspace
from orrery.llm.data import Example
from orrery.llm.models import build_tiny_model
from orrery.llm.sequence import build_training_sequence

# cuBLAS reads its workspace setting when it first starts. GPU tests share one
# process, so fix it once here, before any test can touch CUDA; the entry
# points' main() functions do the same for real commands.
configure_cuda_workspace()


# Both acceptance controllers must face this exact versioned opponent so their
# results remain comparable when either test is changed.
OPPONENT = "heuristic-v1:aggression=1.2,defense=0.1,economy=1,efficiency=1"


@dataclass(frozen=True)
class Outcome:
    """The replay identity and final result of one completed game."""

    seed: int
    seat: int
    reward: float
    turns: int


@dataclass(frozen=True)
class GameRun:
    """Results and protocol evidence returned by the shared game driver."""

    outcomes: tuple[Outcome, ...]
    environment_steps: int
    error_count: int


# A controller receives active episodes in sorted environment-ID order and
# returns one protocol action list for every active ID.
Controller = Callable[
    [Mapping[int, Episode]],
    Mapping[int, Sequence[SlotAction]],
]

# A stateful controller can use this hook to start fresh episode-owned state.
# It is called for every successful reset, even when a reused slot receives the
# same scenario seed and learner seat as its previous episode.
ResetHook = Callable[[Sequence[Episode]], None]


class StubTokenizer:
    """A stand-in for the real tokenizer, so LLM tests need no download.

    It gives one token per character: the ID of a character is its Unicode
    number plus one, so "a" (97) becomes 98. The end token is ID 0, which no
    character can produce, so a test can count end tokens exactly.

    It also records every encode() call. Comparing IDs alone cannot show
    whether the board and move were encoded separately: with one token per
    character, encoding them together gives the same IDs. The record can.
    """

    def __init__(self) -> None:
        # name_or_path is what the real tokenizer reports as its source; error
        # messages name it.
        self.name_or_path = "stub"
        # eos_token_id is the end token's ID. A test sets it to None to act
        # like a tokenizer that has no end token.
        self.eos_token_id: int | None = 0
        # calls holds (text, add_special_tokens) for each encode(), in order.
        self.calls: list[tuple[str, bool]] = []

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        """Record the call, then return one ID per character."""

        self.calls.append((text, add_special_tokens))
        return [ord(character) + 1 for character in text]


@pytest.fixture
def stub_tokenizer() -> StubTokenizer:
    """Give each test a fresh stub, so recorded calls never carry over."""

    return StubTokenizer()


class CharTokenizer:
    """A stand-in whose token IDs are small enough for the tiny model.

    StubTokenizer's IDs are Unicode numbers, which have no upper limit. A
    model has one place per ID, so this one numbers the 95 printable ASCII
    characters 0 to 94, the newline 95, and its end token 96.
    """

    def __init__(self) -> None:
        self.name_or_path = "char-stand-in"
        characters = [chr(code) for code in range(32, 127)] + ["\n"]
        self.ids = {character: i for i, character in enumerate(characters)}
        self.eos_token_id = len(characters)

    def __len__(self) -> int:
        """Return the vocabulary's size, end token included, as the real one does."""

        return len(self.ids) + 1

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        """Return one ID per character."""

        return [self.ids[character] for character in text]


@pytest.fixture
def char_tokenizer() -> CharTokenizer:
    """Give each test the stand-in tokenizer that fits the tiny model."""

    return CharTokenizer()


@pytest.fixture
def tiny(char_tokenizer: CharTokenizer) -> Any:
    """Give each test its own tiny random Qwen3. Needs the `llm` group."""

    return build_tiny_model(vocab_size=len(char_tokenizer), seed=0)


@pytest.fixture
def make_example(char_tokenizer: CharTokenizer) -> Callable[[str, str], Example]:
    """Give a function that builds an Example from text, as load_examples() does."""

    def build(board: str, move: str) -> Example:
        sequence = build_training_sequence(char_tokenizer, board, move)
        return Example(0, 0, 0, sequence.input_ids, sequence.first_answer_token)

    return build


@pytest.fixture(scope="session")
def env_command(tmp_path_factory: pytest.TempPathFactory) -> tuple[str, ...]:
    """Build one isolated environment executable for Python integration tests.

    A session fixture runs once for the complete pytest process. Every test that
    asks for ``env_command`` reuses the same compiled Go binary, avoiding a
    separate compilation for each game test.
    """

    # pytest owns this temporary directory and cleans it after the test session,
    # so the compiled binary never appears as a repository change.
    executable = tmp_path_factory.mktemp("go-env") / "orrery-env"
    # check=True turns a compiler failure into an immediate test setup failure
    # instead of returning a path to an executable that does not exist.
    subprocess.run(
        ["go", "build", "-o", str(executable), "./cmd/env"],
        cwd=REPOSITORY_ROOT,
        check=True,
    )
    # EnvClient accepts a command sequence. A one-item tuple runs this exact
    # executable without another shell or `go run` wrapper.
    return (str(executable),)


def run_games(
    env_command: tuple[str, ...],
    *,
    players: int,
    game_count: int,
    batch_size: int,
    decide: Controller,
    on_reset: ResetHook | None = None,
) -> GameRun:
    """Play complete games while one shared loop owns the env protocol.

    The caller supplies the controller-specific decision function and may
    supply a reset hook for episode-owned state. This driver consistently
    handles sorted IDs, reset scheduling, termination, truncation rejection,
    and protocol error reporting for every acceptance controller.
    """

    outcomes: list[Outcome] = []
    active: dict[int, Episode] = {}
    environment_steps = 0

    def install_reset_episodes(episodes: Sequence[Episode]) -> None:
        """Notify the controller, then expose each fresh episode as active."""

        # Notify before the next decision. A reset is a lifecycle event in its
        # own right; comparing seed and seat cannot reliably infer that it
        # happened because a later schedule may deliberately repeat both.
        if on_reset is not None:
            on_reset(episodes)
        for episode in episodes:
            active[episode.env_id] = episode

    with EnvClient(env_command, players=players) as client:
        metadata = client.create(
            batch_size,
            (0, 1_000_000),
            OPPONENT,
            schedule=SCHEDULE_TRAIN_V2,
            cursor=0,
        )
        assert metadata["opponent"] == OPPONENT
        assert metadata["schedule"] == SCHEDULE_TRAIN_V2
        assert client.schedule == SCHEDULE_TRAIN_V2
        assert client.cursor == 0

        initial_ids = list(range(min(batch_size, game_count)))
        install_reset_episodes(client.reset(initial_ids))

        while active:
            # Building a new dictionary in sorted order gives every controller
            # the same stable mapping between environment IDs and batch rows.
            ordered_active = {env_id: active[env_id] for env_id in sorted(active)}
            decisions = decide(ordered_active)
            assert set(decisions) == set(active)

            results = client.step(decisions)
            environment_steps += len(results)
            finished_ids: list[int] = []
            for result in results:
                # A response must match a slot just stepped. RL V1 counts only
                # normally terminated games, never external truncations.
                assert result.env_id in active
                assert not result.truncated
                # The end reason and terminated flag describe the same fact.
                assert (result.end_reason != END_ONGOING) == result.terminated
                if result.terminated:
                    outcomes.append(Outcome(result.seed, result.seat, result.reward, result.turn))
                    del active[result.env_id]
                    finished_ids.append(result.env_id)
                else:
                    # StepResult retains the episode identity and supplies the
                    # next authoritative observation returned by Go.
                    active[result.env_id] = result

            # Refill only as many finished slots as the requested total still
            # needs, even when several games end in the same batched step.
            remaining_starts = game_count - len(outcomes) - len(active)
            reset_ids = sorted(finished_ids)[:remaining_starts]
            if reset_ids:
                install_reset_episodes(client.reset(reset_ids))

        return GameRun(
            outcomes=tuple(outcomes),
            environment_steps=environment_steps,
            error_count=client.error_count,
        )
