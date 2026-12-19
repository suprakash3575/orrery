"""Tests for the model pins (orrery/llm/models.py)."""

from __future__ import annotations

import re

from orrery.llm.models import Models
from orrery.llm.tokenizer import TOKENIZER_REPO, TOKENIZER_REVISION

# A full commit ID: exactly 40 lowercase hexadecimal characters. A branch name
# such as "main", or a shortened ID such as "ea980cb", doesn't match.
FULL_COMMIT_ID = re.compile(r"[0-9a-f]{40}")


def test_pins_are_full_commit_ids():
    for pin in Models.all():
        assert FULL_COMMIT_ID.fullmatch(pin.revision), (
            f"{pin.label}: {pin.revision!r} is not a full commit ID"
        )


def test_small_model_pin_matches_tokenizer_pin():
    # The dataset's token counts were made with this tokenizer, so the 0.6B
    # model must be loaded from exactly the same upload.
    pin = Models.get("0.6b")
    assert (pin.repo, pin.revision) == (TOKENIZER_REPO, TOKENIZER_REVISION)
