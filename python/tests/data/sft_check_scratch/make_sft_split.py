"""Scratch: write six small but valid runs for trying `make sft-check`. Not a pytest test.

Each run has 1 seed (4 seat-games) and one example per seat, with a short
board and the move "hold". Unlike the earlier scratch runs, these examples pass
the real dataset check, so `make sft-check` can run both stages end to end.

Run from python/, then from the repository root:
    PYTHONPATH=. uv run python tests/data/sft_check_scratch/make_sft_split.py <root>
    make sft-check SPLIT=train RUNS="<root>/train/*" SFT_OUT=<root>/reports/train

It writes <root>/train/<lineup>/ for each lineup. <root> must be new or
empty: the script never deletes anything, so a mistyped path such as
runs/datasets/teacher-v1 can't erase real data.
"""

import hashlib
import json
import sys
from pathlib import Path

from scripts.check_sft_dataset import BOARD_FORMAT
from scripts.check_sft_split import GAME_MIX

root = Path(sys.argv[1])
# Refuse anything already holding files, rather than clearing it. Example:
# runs/datasets/teacher-v1 holds the real train and validation runs and their reports, and
# clearing it to write six sample runs would lose them all.
if root.exists() and (not root.is_dir() or any(root.iterdir())):
    sys.exit(f"{root} is not a new or empty directory; give one, so nothing in it is lost")

for index, lineup in enumerate(GAME_MIX):
    run = root / "train" / lineup.name.replace("|", "-")
    run.mkdir(parents=True)
    seed = index
    # A longer board for later lineups, so the token shares differ.
    board = "turn 0/500\nplanets\n" + "3 me 42 p3 (512.4,301.0) orbit\n" * (index + 1)
    examples = [
        {
            "seed": seed,
            "seat": seat,
            "turn": 0,
            "lineup": lineup.opponent,
            "format": BOARD_FORMAT,
            "board": board.rstrip("\n"),
            "move": "hold",
        }
        for seat in range(4)
    ]
    data = "".join(json.dumps(example) + "\n" for example in examples).encode()
    (run / "examples.jsonl").write_bytes(data)
    games = [{"seed": seed, "seat": seat, "status": "completed", "finish_turn": 10} for seat in range(4)]
    (run / "games.jsonl").write_text("".join(json.dumps(game) + "\n" for game in games))
    manifest = {
        "seed_start": seed,
        "seeds": 1,
        "examples": len(examples),
        "opponent": lineup.opponent,
        "examples_sha256": hashlib.sha256(data).hexdigest(),
        "board_format": BOARD_FORMAT,
    }
    (run / "manifest.json").write_text(json.dumps(manifest))
print(f"wrote {len(GAME_MIX)} runs under {root / 'train'}")
