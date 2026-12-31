"""Run supervised fine-tuning from one TOML configuration file."""

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from orrery.sft.data import SplitRefused
from orrery.sft.runs.runner import run
from orrery.sft.sft_config import load_config


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="path to a training TOML file")
    args = parser.parse_args(argv)
    try:
        cfg, config_bytes = load_config(args.config)
    except (ValueError, OSError) as err:
        print(f"train_sft: {err}", file=sys.stderr)
        return 1

    # These errors explain themselves in one line. Let anything else, such as
    # a ValueError during training, show its traceback so the bug can be found.
    try:
        best = run(cfg, config_bytes)
    except (OSError, SplitRefused, FloatingPointError) as err:
        print(f"train_sft: {err}", file=sys.stderr)
        return 1

    print(
        f"best epoch {best.epoch}: move match {best.move_match_results.overall_match_rate:.1%}, "
        f"validation loss {best.validation_loss:.3f}"
    )
    return 0


if __name__ == "__main__":
    # Stream progress to stderr as it happens. Keep stdout for the final result.
    logging.basicConfig(format="%(message)s")
    logging.getLogger("orrery.sft").setLevel(logging.INFO)
    sys.exit(main())
