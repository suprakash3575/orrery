import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .sequence import PROMPT_VERSION, build_training_sequence
from .tokenizer import TOKEN_LIMIT, TOKENIZER_REPO, TOKENIZER_REVISION

# CURRENT_COUNTING is how this code builds and counts each sequence: the
# tokenizer, the prompt layout and the length limit. The split check records
# the values it checked with in split-report.json. If any differs now, the
# same examples.jsonl would give different tokens and answer positions from
# the ones that were checked, so the split must be checked again.
CURRENT_COUNTING = {
    "tokenizer_repo": TOKENIZER_REPO,
    "tokenizer_revision": TOKENIZER_REVISION,
    "prompt_version": PROMPT_VERSION,
    "token_limit": TOKEN_LIMIT,
}


class SplitRefused(Exception):
    """The data can't be trained on. The message says why and what to do."""


@dataclass(frozen=True)
class CheckedRun:
    """One run directory whose check passed, and the exact bytes it checked."""

    name: str  # the run's name in split-report.json, e.g. "v2|random|random"
    directory: Path
    examples_bytes: bytes  # examples.jsonl, read once: these bytes are hashed and parsed


@dataclass(frozen=True)
class CheckedSplit:
    split: str  # "train" or "validation", from the report, never a folder name
    runs: tuple[CheckedRun, ...]


@dataclass(frozen=True)
class Example:
    """One training example as token IDs, and where it came from."""

    seed: int  # with seat and turn, names the example in errors
    seat: int
    turn: int
    input_ids: tuple[int, ...]
    first_answer_token: int  # position of the move's first token

    @property
    def length(self) -> int:
        return len(self.input_ids)

    @property
    def answer_length(self) -> int:
        # The move and its end token: the tokens the model is graded on.
        return len(self.input_ids) - self.first_answer_token


@dataclass(frozen=True)
class Batch:
    """Examples padded on the right to the same length.

    Plain lists, so this file needs no torch. The training loop turns
    them into tensors.
    """

    input_ids: list[list[int]]  # one row per example
    attention_mask: list[list[int]]  # 1 on real tokens, 0 on padding
    loss_mask: list[list[int]]  # 1 on the move and end token, 0 elsewhere, padding included
    real_tokens: int  # tokens from examples (1.5)
    padding_tokens: int  # tokens added to fill rows (1.5)


def load_examples(split: CheckedSplit, tokenizer: Any) -> list[Example]:
    """Turn every line of every run into an Example, in file order."""
    examples = []
    for run in split.runs:
        for line in run.examples_bytes.decode("utf-8").splitlines():
            row = json.loads(line)
            # The same function the dataset check counted with, so the tokens
            # trained on are exactly the tokens it checked.
            sequence = build_training_sequence(tokenizer, row["board"], row["move"])
            examples.append(
                Example(
                    row["seed"], row["seat"], row["turn"], sequence.input_ids, sequence.first_answer_token
                )
            )
    return examples


def read_checked_split(report_path: Path, expected: str) -> CheckedSplit:
    """Return the split only if every check passed and no file changed since."""
    report = json.loads(report_path.read_text())
    if report.get("passed") is not True:
        raise SplitRefused(f"{report_path}: the split check did not pass")
    if report["split"] != expected:
        raise SplitRefused(f"{report_path} is the {report['split']} split, not {expected}")
    # The report must have been checked the way this code counts. Example: a
    # report from prompt-v1, read after the separator changed and the
    # version became prompt-v2, checked tokens this code no longer builds.
    for name, current in CURRENT_COUNTING.items():
        if report.get(name) != current:
            raise SplitRefused(
                f"{report_path}: {name} is {report.get(name)!r}, but this code uses "
                f"{current!r}; run make sft-check again"
            )

    runs = []
    for entry in report["runs"]:
        directory = Path(entry["directory"])
        check = json.loads((directory / "check-report.json").read_text())
        if check.get("passed") is not True:
            raise SplitRefused(f"{directory}/check-report.json: the dataset check did not pass")
        # Read the file once, then hash and parse those same bytes. Hashing
        # the file and reading it again later would leave a moment where it
        # could change in between.
        data = (directory / "examples.jsonl").read_bytes()
        sha256 = hashlib.sha256(data).hexdigest()
        if sha256 != check["examples_sha256"]:
            raise SplitRefused(
                f"{directory}/examples.jsonl: SHA-256 differs from its "
                "check-report.json; run make sft-check again"
            )
        # The run's own check report isn't enough: a run directory swapped for
        # another checked run, examples and check report together, still
        # agrees with itself. The split report recorded which examples it
        # accepted, so the file must also match that. A report written before
        # the split check recorded this value has none, and is refused too.
        if sha256 != entry.get("examples_sha256"):
            raise SplitRefused(
                f"{directory}/examples.jsonl: SHA-256 is not the one {report_path.name} "
                "recorded for this run; run make sft-check again"
            )
        runs.append(CheckedRun(entry["name"], directory, data))
    return CheckedSplit(report["split"], tuple(runs))


def make_batch(examples: list[Example], pad_id: int) -> Batch:
    """Pad every example on the right to the longest one, and build both masks.

    Example: two examples, with pad_id 151643 (Qwen3's padding ID).
        A: length 5, first_answer_token 3   (3 board/separator tokens, then the move and E)
        B: length 4, first_answer_token 2   (2 board/separator tokens, then the move and E)
    """
    width = max(e.length for e in examples)
    # width = max(5, 4) = 5: every row will be 5 tokens long.
    ids, attention, loss = [], [], []
    for e in examples:
        pad = width - e.length
        # A: pad = 5 - 5 = 0, nothing added.
        # B: pad = 5 - 4 = 1, one filler token added.
        ids.append(list(e.input_ids) + [pad_id] * pad)
        # A: [b, b, b, m, E]
        # B: [b, b, m, E, 151643]
        # Both masks come from the example's length and first_answer_token,
        # never from the token IDs: the padding ID can also be a real token.
        # In B, E is also 151643, so "token != pad_id" would wrongly hide it.
        attention.append([1] * e.length + [0] * pad)
        # A: [1]*5 + [0]*0     = [1, 1, 1, 1, 1]
        # B: [1]*4 + [0]*1     = [1, 1, 1, 1, 0]   the model never reads the filler
        loss.append([0] * e.first_answer_token + [1] * e.answer_length + [0] * pad)
        # A: [0]*3 + [1]*2 + [0]*0 = [0, 0, 0, 1, 1]
        # B: [0]*2 + [1]*2 + [0]*1 = [0, 0, 1, 1, 0]   graded on m and E only
    real = sum(e.length for e in examples)
    # real = 5 + 4 = 9 tokens from the examples.
    # padding = width × rows - real = 5 × 2 - 9 = 1 filler token.
    return Batch(ids, attention, loss, real, width * len(examples) - real)


def fill_batches(examples: list[Example], token_budget: int, pad_id: int) -> list[Batch]:
    """Sort by length, then fill each batch until the next example won't fit.

    Example: token_budget 4,000, and six examples in their shuffled order:
        A 1,900   B 600   C 1,850   D 700   E 1,800   F 650
    """
    batches, current = list(), list()
    # sorted() is stable: examples of equal length keep their shuffled order.
    # Sorted: B 600, F 650, D 700, E 1,800, C 1,850, A 1,900.
    sorted_examples = sorted(examples, key=lambda e: e.length)
    for e in sorted_examples:
        # An example longer than the whole budget fits no batch, even alone.
        # Example: one of 4,911 tokens with a budget of 4,000 stops here.
        # It is never cut short: that would lose part of the board.
        if e.length > token_budget:
            raise SplitRefused(
                f"seed {e.seed} (seat {e.seat}, turn {e.turn}) is {e.length:,} tokens, "
                f"over the {token_budget:,} token budget; raise the budget"
            )
        # A batch costs (its longest example) × (its examples). Sorted, the
        # newcomer is the longest, so adding it would cost e.length × (rows + 1).
        #   B: current is empty, so B starts batch 1.        current = [B]
        #   F: 650 × 2 = 1,300, fits.                        current = [B, F]
        #   D: 700 × 3 = 2,100, fits.                        current = [B, F, D]
        #   E: 1,800 × 4 = 7,200, over 4,000: close [B, F, D], E starts batch 2.
        #   C: 1,850 × 2 = 3,700, fits.                      current = [E, C]
        #   A: 1,900 × 3 = 5,700, over 4,000: close [E, C], A starts batch 3.
        if current and e.length * (len(current) + 1) > token_budget:
            batches.append(make_batch(current, pad_id))
            current = list()
        current.append(e)
    # The loop ends with A still waiting in current: close it as the last batch.
    if current:
        batches.append(make_batch(current, pad_id))
    # batches = [B, F, D] padded to 700, [E, C] padded to 1,850, [A] at 1,900.
    # Tokens 2,100 + 3,700 + 1,900 = 7,700, of which 7,500 are real and 200 padding.
    return batches


def window_batches(order: list[Example], window: int, token_budget: int, pad_id: int) -> list[Batch]:
    """Sort and batch each window of `order` on its own.

    A window is a slice of the shuffled examples. Examples in different
    windows never share a batch, so each epoch's shuffle gives them new
    batch partners.

    Example: A to H are 400 to 470 tokens, the order is C G A F H B E D,
    the window is 4 and the budget is 1,000:
        window C G A F sorts to A C F G: batches AC, FG
        window H B E D sorts to B D E H: batches BD, EH
    A and B are in different windows, so they can't share a batch.
    """
    # A window below 1 makes no sense. A negative one would also fail
    # silently: range() would give no windows, so no batches at all.
    if window < 1:
        raise ValueError(f"window must be at least 1, not {window}")
    batches = []
    # order[0:4], then order[4:8], and so on. The last window may be shorter.
    for start in range(0, len(order), window):
        batches += fill_batches(order[start : start + window], token_budget, pad_id)
    return batches


def epoch_batches(
    examples: list[Example], token_budget: int, pad_id: int, seed: int, epoch: int, window: int
) -> list[Batch]:
    """The batches for one epoch, in training order."""
    # A generator of its own: other code calling random can't move it along.
    rng = random.Random(seed + epoch)
    order = list(examples)
    rng.shuffle(order)  # a new order each epoch, so new windows
    batches = window_batches(order, window, token_budget, pad_id)
    rng.shuffle(batches)  # long and short batches mix through the epoch
    return batches
