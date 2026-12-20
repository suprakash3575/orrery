import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from orrery.llm.data import SplitRefused, epoch_batches, load_examples, read_checked_split
from orrery.llm.tokenizer import load_tokenizer


def positive_int(text: str) -> int:
    """Read a whole number of at least 1, for argparse.

    Checked while the arguments are read, so a bad value such as
    --window 0 stops at once with a usage message, before the tokenizer
    loads and the split is tokenized.
    """

    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, not {value}")
    return value


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build one epoch of SFT batches and print their totals.")
    parser.add_argument("split_report", type=Path, help="the split's split-report.json")
    parser.add_argument("--split", choices=("train", "validation"), default="train")
    parser.add_argument("--token-budget", type=positive_int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    # How many shuffled examples are sorted and batched together.
    parser.add_argument("--window", type=positive_int, required=True)
    args = parser.parse_args(argv)

    try:
        split = read_checked_split(args.split_report, expected=args.split)
        tokenizer = load_tokenizer()
        examples = load_examples(split, tokenizer)
        # Only the first epoch is needed to count the batches and tokens.
        # Later epochs shuffle in a different order, but they hold the same
        # examples, so their totals come out about the same. Building them
        # would only repeat the work.
        batches = epoch_batches(
            examples, args.token_budget, tokenizer.pad_token_id, args.seed, epoch=0, window=args.window
        )
    except SplitRefused as error:
        print(error, file=sys.stderr)
        return 1

    # A checked split can hold no examples: the checks allow empty runs. There
    # is then nothing to batch or train on. Without this, the padding share
    # below would divide 0 by 0, and max() would get nothing to compare.
    if not examples:
        print(
            f"{args.split_report}: the split has no examples, so there is nothing to batch", file=sys.stderr
        )
        return 1

    real = sum(b.real_tokens for b in batches)
    padding = sum(b.padding_tokens for b in batches)
    print(
        f"window {args.window:,}: {len(examples):,} examples in {len(batches):,} batches; "
        f"{real:,} real tokens, {padding / (real + padding):.1%} padding"
    )
    print(
        f"longest example: {max(e.length for e in examples):,} tokens; "
        f"longest answer: {max(e.answer_length for e in examples)} tokens"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
