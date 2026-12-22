import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from orrery.llm.data import SplitRefused, epoch_updates, fill_batches, load_examples, read_checked_split
from orrery.llm.tokenizer import load_tokenizer


def positive_int(text: str) -> int:
    """Read a whole number of at least 1, for argparse.

    Checked while the arguments are read, so a bad value such as
    --tokens-per-update 0 stops at once with a usage message, before the tokenizer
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
    parser.add_argument(
        "--window", type=positive_int, required=True, help="examples to sort together by length"
    )
    # Target number of real tokens per weight change.
    parser.add_argument("--tokens-per-update", type=positive_int, required=True)
    args = parser.parse_args(argv)

    try:
        split = read_checked_split(args.split_report, expected=args.split)
        tokenizer = load_tokenizer()
        examples = load_examples(split, tokenizer)
        updates = epoch_updates(examples, args.tokens_per_update, args.seed, epoch=0, window=args.window)
        # Count one update at a time so we never hold a padded epoch in memory.
        real = padding = batch_count = 0
        for update in updates:
            for batch in fill_batches(update, args.token_budget, tokenizer.pad_token_id):
                real += batch.real_tokens
                padding += batch.padding_tokens
                batch_count += 1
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

    print(
        f"{len(examples):,} examples in {len(updates):,} updates and {batch_count:,} batches; "
        f"{real:,} real tokens, {padding / (real + padding):.1%} padding"
    )
    print(
        f"longest example: {max(e.length for e in examples):,} tokens; "
        f"longest answer: {max(e.answer_length for e in examples)} tokens"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
