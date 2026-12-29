"""Generation with scripted answers and a tiny Qwen3 model."""

from types import SimpleNamespace

import pytest
import torch

from orrery.llm import generate
from orrery.llm.generate import Answer, generate_moves
from orrery.llm.models import build_tiny_model
from orrery.llm.sequence import SEPARATOR


class CharTokenizer:
    """One character per token makes positions and cutoffs easy to check."""

    chars = "".join(chr(i) for i in range(32, 127)) + "\n"
    eos_token_id = len(chars)
    pad_token_id = None

    def __len__(self):
        return len(self.chars) + 1

    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        return [self.chars.index(c) for c in text]

    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        assert not skip_special_tokens and not clean_up_tokenization_spaces
        return "".join(self.chars[i] for i in ids)


@pytest.fixture
def char_tokenizer():
    return CharTokenizer()


class ScriptedModel(torch.nn.Module):
    """Writes each row's script in order, whatever it reads."""

    def __init__(self, scripts: list[list[int]], vocab: int) -> None:
        super().__init__()
        self.scripts, self.vocab = scripts, vocab
        self.anchor = torch.nn.Parameter(torch.zeros(1))  # gives generate_moves() a device
        self.calls: list[dict[str, list]] = []

    def forward(self, input_ids, attention_mask, position_ids, cache, use_cache, logits_to_keep):
        assert use_cache and logits_to_keep == 1
        assert torch.is_inference_mode_enabled()
        if cache is not None:
            assert input_ids.shape[1] == 1
        # Recorded, so a test can check exactly what generation sent.
        self.calls.append({"positions": position_ids.tolist(), "mask": attention_mask.tolist()})
        step = 0 if cache is None else cache + 1
        # Example - torch.zeros(2,1,5)
        # [
        # [[0., 0., 0., 0., 1.]],  # Board A predicts end
        # [[0., 0., 1., 0., 0.]],  # Board B predicts >
        # ]
        logits = torch.zeros(input_ids.shape[0], 1, self.vocab)
        for row, script in enumerate(self.scripts):
            last_index = len(script) - 1
            current_index = min(step, last_index)
            token_id = script[current_index]
            logits[row, -1, token_id] = 1.0
        # The "cache" is just the step number: enough to know where it is.
        return SimpleNamespace(logits=logits, cache=step)


@pytest.mark.parametrize(
    ("letters", "cap", "text", "stopped"),
    [
        ("aaa", 4, "aaa", True),  # 3 letters + end token = 4 tokens: within the cap
        ("aaaa", 4, "aaaa", False),  # the cap is reached before the end token
    ],
)
def test_generation_stops_at_end_token_or_cap(char_tokenizer, letters, cap, text, stopped):
    eos = char_tokenizer.eos_token_id
    model = ScriptedModel([char_tokenizer.encode(letters) + [eos]], vocab=len(char_tokenizer))
    assert generate_moves(model, char_tokenizer, ["board"], cap) == [Answer(text, stopped)]


def test_rows_finish_at_different_times(char_tokenizer):
    eos, enc = char_tokenizer.eos_token_id, char_tokenizer.encode
    scripts = [enc("hold") + [eos], enc("2>5 4") + [eos], enc("xxxxxxxx")]
    model = ScriptedModel(scripts, vocab=len(char_tokenizer))
    answers = generate_moves(model, char_tokenizer, ["a", "bb", "ccc"], cap=7)
    assert answers == [Answer("hold", True), Answer("2>5 4", True), Answer("xxxxxxx", False)]


def test_generation_never_writes_unknown_tokens(char_tokenizer):
    # The model's vocabulary is 10 bigger than the tokenizer's, and its
    # script picks the first unknown ID: generation must not write it.
    unknown = len(char_tokenizer)
    model = ScriptedModel([[unknown]], vocab=len(char_tokenizer) + 10)
    [answer] = generate_moves(model, char_tokenizer, ["board"], cap=3)
    assert all(c in char_tokenizer.chars for c in answer.text)


def test_generation_refuses_a_board_too_long(char_tokenizer, monkeypatch):
    monkeypatch.setattr(generate, "TOKEN_LIMIT", 20)
    model = ScriptedModel([[0]], vocab=len(char_tokenizer))
    # "x" * 10 plus the separator is under 20 tokens; plus a cap of 10 is over.
    assert generate.fits(10, 10)
    with pytest.raises(ValueError, match="over the 20-token limit"):
        generate_moves(model, char_tokenizer, ["x" * 10], cap=10)


def test_generation_feeds_positions_in_order(char_tokenizer):
    eos, sep = char_tokenizer.eos_token_id, len(SEPARATOR)
    model = ScriptedModel([[0, 0, eos], [0, 0, eos]], vocab=len(char_tokenizer))
    generate_moves(model, char_tokenizer, ["ab", "abcd"], cap=3)
    short, long = 2 + sep, 4 + sep  # each prompt's real tokens
    first = model.calls[0]
    # The shorter row is padded on the left by 2; its real tokens count from 0.
    assert first["positions"][0] == [0, 0] + list(range(short))
    assert first["positions"][1] == list(range(long))
    assert first["mask"][0] == [0, 0] + [1] * short
    for step, call in enumerate(model.calls):
        assert call["mask"] == [[0, 0] + [1] * (short + step), [1] * (long + step)]
    # Each token fed back gets its row's next position.
    assert [c["positions"] for c in model.calls[1:]] == [[[short], [long]], [[short + 1], [long + 1]]]


def test_left_padding_gives_same_answer_as_alone(char_tokenizer):
    tiny = build_tiny_model(len(char_tokenizer), seed=0).eval()
    [alone] = generate_moves(tiny, char_tokenizer, ["ab"], cap=5)
    beside, _ = generate_moves(tiny, char_tokenizer, ["ab", "a much longer board"], cap=5)
    assert beside == alone
