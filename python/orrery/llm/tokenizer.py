"""Which tokenizer the LLM track uses, pinned to one exact upload.

A tokenizer turns text into token IDs, the numbers a language model reads.
A pretrained model only understands the IDs its own tokenizer produces, so
the dataset check and the trainer must both load exactly this one.

Importing this module does not import transformers: only load_tokenizer()
does. Code that needs just the constants below, such as the split check and
the CI tests, therefore runs without the optional `llm` dependency group.
"""

from __future__ import annotations

from typing import Any

# TOKENIZER_REPO names the model on the Hugging Face Hub whose tokenizer we
# use. The O2 pilot compares its token IDs with the larger sizes' tokenizers
# on the same examples, to confirm one tokenizer serves all three.
TOKENIZER_REPO = "Qwen/Qwen3-0.6B-Base"

# TOKENIZER_REVISION is one exact commit of that repository: the full commit
# ID, never a branch name such as "main". A branch can move to a new upload
# that splits text differently, which would silently change every token count.
TOKENIZER_REVISION = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"

# CONTEXT_TOKENS is the most tokens the model can read at once, from the
# model's own config.json (max_position_embeddings) at TOKENIZER_REVISION.
CONTEXT_TOKENS = 32_768

# TOKEN_LIMIT is the longest training sequence O2 accepts. It keeps a quarter
# of the context free as a safety margin, so a board somewhat longer than any
# seen in the dataset still fits when the model plays.
TOKEN_LIMIT = CONTEXT_TOKENS * 3 // 4


def load_tokenizer() -> Any:
    """Load the pinned tokenizer, downloading its files on first use.

    The files are cached by huggingface_hub, so later calls read them from
    disk. Needs the `llm` group: `uv run --group llm ...`.
    """

    # Imported here, not at the top of the file, so importing this module
    # never needs transformers (see the module docstring).
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(TOKENIZER_REPO, revision=TOKENIZER_REVISION)
