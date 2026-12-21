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
from typing import TYPE_CHECKING, Any

from .tokenizer import TOKENIZER_REPO, TOKENIZER_REVISION

if TYPE_CHECKING:
    # Only for the type hint: importing torch here would make every import of
    # this module load torch, which the pins alone don't need.
    import torch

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


def load_model(pin: ModelPin, dtype: torch.dtype) -> Any:
    """Load a pinned model, with its weights in the given number format.

    The weights are downloaded on first use and cached by huggingface_hub,
    so later calls read them from disk. Needs the `llm` group:
    `uv run --group llm ...`.
    """

    # Imported here, not at the top of the file, so importing this module
    # never needs transformers (see the module docstring).
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(pin.repo, revision=pin.revision, dtype=dtype)


def build_tiny_model(vocab_size: int, seed: int) -> Any:
    """Build a two-layer Qwen3 with random weights, in fp32, to test the loop.

    It is the same kind of model as the real ones, only far smaller, so the
    training loop can run on a CPU in seconds with nothing downloaded.
    vocab_size must be at least the tokenizer's size, so that every token ID
    has a place in the model.
    """

    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    # The weights are drawn at random, so fix the seed: the same seed always
    # gives the same model, and so the same test results.
    torch.manual_seed(seed)
    config = Qwen3Config(
        vocab_size=vocab_size,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        dtype=torch.float32,
    )
    return Qwen3ForCausalLM(config)


def load_for_training(label: str, vocab_size: int, seed: int, device: str) -> Any:
    """Return the model a run config names, on the device and ready to train.

    vocab_size and seed are used by the tiny model only: a pinned model's
    vocabulary and weights come from its upload.
    """

    import torch

    if label == TINY_MODEL:
        model = build_tiny_model(vocab_size, seed)
    else:
        # fp32 stores each weight in 32 bits, bf16 in 16. Near 1.0, bf16's
        # next number up is 1.0078, so adding an update of 0.001 rounds
        # straight back to 1.0 and the weight never moves. fp32 keeps it.
        model = load_model(Models.get(label), torch.float32)
    model.to(device)
    # from_pretrained() returns the model in evaluation mode, which turns off
    # training-only behaviour such as dropout.
    model.train()
    return model
