"""Which models the trainer can load, each pinned to one exact upload.

A model on the Hugging Face Hub can be uploaded again under the same name,
with different weights or a different tokenizer. Pinning each model to one
commit means a run always trains, and later reloads, exactly the model its
manifest names.

Every script that loads a model goes through Models, never a model name typed
somewhere else, so there is one place to change if a pin ever moves.

Importing this module does not import transformers: only the functions that
build or load a model do. Code that needs just the pins therefore runs
without the optional `llm` dependency group.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from .tokenizer import TOKENIZER_REPO, TOKENIZER_REVISION

if TYPE_CHECKING:
    # Only for the type hint: importing torch here would make every import of
    # this module load torch, which the pins alone don't need.
    import torch
    from transformers import Qwen3ForCausalLM

# TINY_MODEL is the name a run config uses for build_tiny_model()'s stand-in.
# It isn't a pin: its weights are random, not loaded from an upload.
TINY_MODEL = "tiny"


@dataclass(frozen=True)
class ModelPin:
    """One model the trainer can load, at one exact upload."""

    # label is how run configs name the model, e.g. "1.7b". Models refuses
    # two pins with the same label.
    label: str
    # repo is the model's repository on the Hugging Face Hub.
    repo: str
    # revision is one exact commit of that repository: the full 40-character
    # commit ID, never a branch name such as "main", which can move to a new
    # upload at any time.
    revision: str


def _index_by_label(pins: Iterable[ModelPin]) -> dict[str, ModelPin]:
    """Map each pin's label to the pin, refusing a label used twice.

    A second pin with the same label would silently replace the first, and a
    config naming that label would load a different model than its author
    meant. The dict keeps the pins in the order given, so listing them always
    gives the same order, and so the same output.
    """
    by_label: dict[str, ModelPin] = {}
    for pin in pins:
        if pin.label == TINY_MODEL:
            raise ValueError(f"label {TINY_MODEL!r} is reserved for the random test model")
        if pin.label in by_label:
            raise ValueError(f"two model pins share the label {pin.label!r}")
        by_label[pin.label] = pin
    return by_label


class Models:
    """Every model the trainer can load, looked up by label.

    A static class: it is never instantiated, and every helper is a class
    method, used as Models.get("1.7b"). The helpers answer the questions
    scripts ask about the pins, so no script needs to know how they are
    stored.
    """

    # _PINS are every model the trainer can load.
    #
    # The dataset check counted tokens with the 0.6B model's tokenizer only.
    # The 1.7B and 4B revisions below are the uploads whose tokenizers were
    # compared with it and found to give exactly the same token IDs, so the
    # dataset's token counts and length limit hold for them too. Loading any
    # other revision would need that comparison again.
    _PINS = (
        # The 0.6B reuses tokenizer.py's constants, so the two can't drift.
        ModelPin("0.6b", TOKENIZER_REPO, TOKENIZER_REVISION),
        ModelPin("1.7b", "Qwen/Qwen3-1.7B-Base", "ea980cb0a6c2ae4b936e82123acc929f1cec04c1"),
        ModelPin("4b", "Qwen/Qwen3-4B-Base", "906bfd4b4dc7f14ee4320094d8b41684abff8539"),
    )

    # _BY_LABEL is built once, when the module is imported, so a repeated
    # label fails at import, before any script can load the wrong model.
    _BY_LABEL = _index_by_label(_PINS)

    @classmethod
    def get(cls, label: str) -> ModelPin:
        """Return the pin a config names, e.g. "1.7b"."""
        try:
            return cls._BY_LABEL[label]
        except KeyError:
            known = ", ".join(repr(known) for known in cls._BY_LABEL)
            raise KeyError(f"no model pin {label!r}; known labels: {known}") from None

    @classmethod
    def all(cls) -> tuple[ModelPin, ...]:
        """Return every pin, in the order they are listed above."""
        return tuple(cls._BY_LABEL.values())

    @classmethod
    def tokenizer_comparisons(cls) -> tuple[tuple[str, str], ...]:
        """Return (repo, revision) for every model besides the dataset's tokenizer.

        These are the tokenizers compare_tokenizers.py compares with the one
        the dataset check used. The reference itself is left out by
        repository and revision, not by label, so it can never be compared
        with itself.
        """
        return tuple(
            (pin.repo, pin.revision)
            for pin in cls._BY_LABEL.values()
            if (pin.repo, pin.revision) != (TOKENIZER_REPO, TOKENIZER_REVISION)
        )


def resolve_training_model(label: str) -> ModelPin | None:
    """Return the pinned upload, or None to build the random test model."""

    if label == TINY_MODEL:
        return None
    try:
        return Models.get(label)
    except KeyError as err:
        raise ValueError(f"{err.args[0]} or {TINY_MODEL!r} for tests") from err


def load_model(pin: ModelPin, dtype: torch.dtype) -> Qwen3ForCausalLM:
    """Load a pinned model, with its weights in the given number format.

    The weights are downloaded on first use and cached by huggingface_hub,
    so later calls read them from disk. Needs the `llm` group:
    `uv run --group llm ...`.
    """

    # Imported here, not at the top of the file, so importing this module
    # never needs transformers (see the module docstring).
    from transformers import AutoModelForCausalLM, Qwen3ForCausalLM

    model = AutoModelForCausalLM.from_pretrained(pin.repo, revision=pin.revision, dtype=dtype)
    # The answer-only forward pass calls Qwen3's body and output layer separately.
    if not isinstance(model, Qwen3ForCausalLM):
        raise TypeError(f"{pin.repo} loaded {type(model).__name__}, expected Qwen3ForCausalLM")
    return model


def load_trained_model(folder: Path, device: str) -> Qwen3ForCausalLM:
    """Load the weights a training run saved, ready to play.

    folder is the one best.json names, such as runs/sft/tiny-001/weights/epoch-1.
    """

    # Without this check, a mistyped path could be taken for the name of a
    # model on the Hugging Face Hub, which gives a confusing error.
    if not folder.is_dir():
        raise FileNotFoundError(f"no saved weights at {folder}")

    import torch
    from transformers import Qwen3ForCausalLM

    # Keep the 32-bit weights used in training. Validation scored the model
    # with them, so playing should start from the same numbers. If the run
    # used bf16, generate inside sft.autocast() too, as validation does.
    model = Qwen3ForCausalLM.from_pretrained(folder, dtype=torch.float32, local_files_only=True)
    model.to(device)
    model.eval()  # Turn off training-only behaviour such as dropout.
    return model


def build_tiny_model(vocab_size: int, seed: int) -> Qwen3ForCausalLM:
    """Build a two-layer Qwen3 with random weights, in fp32, to test the loop.

    It is the same kind of model as the real ones, only far smaller, so the
    training loop can run on a CPU in seconds with nothing downloaded.
    vocab_size must be at least the tokenizer's size, so that every token ID
    has a place in the model.
    """

    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    # Keep the same building blocks as the larger Qwen3 models, but make
    # them small enough to test a training step on the CPU.
    config = Qwen3Config(
        # Each token ID needs an input entry and a possible output score.
        # A vocabulary of 97 covers IDs 0 through 96.
        vocab_size=vocab_size,
        # Each layer passes 64 numbers per token to the next layer.
        hidden_size=64,
        # The feed-forward network processes each token separately. It
        # expands those 64 numbers to 128, then reduces them back to 64.
        intermediate_size=128,
        # Each of the two layers first combines information across tokens
        # using attention, then applies its own feed-forward network.
        num_hidden_layers=2,
        # Four attention heads independently decide how much weight to
        # give each token seen so far, including the current one.
        num_attention_heads=4,
        # Heads compare queries with keys to choose how to mix values.
        # With 4 heads and 2 sets of keys and values, each pair of heads
        # shares one set but still makes its own queries.
        num_key_value_heads=2,
        # Each head returns 16 numbers per token. Joining the four
        # outputs gives 4 × 16 = 64 numbers before the output projection.
        head_dim=16,
        # Store weights as 32-bit floats so small updates keep more precision.
        dtype=torch.float32,
    )
    # Building the model should give repeatable weights without changing
    # which random number the caller gets next. fork_rng saves the CPU
    # random number generator's state on entry and restores it when we
    # leave the block, even through a return or an exception.
    #
    # We build the weights on the CPU, so devices=[] skips saving any GPU
    # generators. load_for_training moves the finished model to its device.
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        # Seed only the CPU generator. torch.manual_seed would also reset
        # the GPU generators, whose states we didn't save.
        torch.default_generator.manual_seed(seed)
        return Qwen3ForCausalLM(config)


def load_for_training(label: str, vocab_size: int, seed: int, device: str) -> Qwen3ForCausalLM:
    """Return the model a run config names, on the device and ready to train.

    vocab_size and seed are used by the tiny model only: a pinned model's
    vocabulary and weights come from its upload.
    """

    import torch

    pin = resolve_training_model(label)
    if pin is None:
        model = build_tiny_model(vocab_size, seed)
    else:
        # fp32 stores each weight in 32 bits, bf16 in 16. Near 1.0, bf16's
        # next number up is 1.0078, so adding an update of 0.001 rounds
        # straight back to 1.0 and the weight never moves. fp32 keeps it.
        model = load_model(pin, torch.float32)
    model.to(device)
    # from_pretrained() returns the model in evaluation mode, which turns off
    # training-only behaviour such as dropout.
    model.train()
    return model
