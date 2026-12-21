"""Tests for the SFT training loop's pieces (orrery/llm/sft.py, and loading in models.py)."""

from __future__ import annotations

import random
import re
from pathlib import Path

import pytest
import torch

from orrery.env_client import REPOSITORY_ROOT
from orrery.llm import models
from orrery.llm.data import make_batch
from orrery.llm.models import Models, build_tiny_model, load_for_training
from orrery.llm.sft import answer_logits, load_config, seed_everything, to_tensors

TINY_CONFIG = REPOSITORY_ROOT / "configs" / "o3" / "tiny.toml"


def write_config(path: Path, key: str, line: str) -> None:
    """Write tiny.toml to path with one key's line swapped for another line."""

    kept = [row for row in TINY_CONFIG.read_text().splitlines() if not row.startswith(f"{key} =")]
    path.write_text("\n".join([*kept, line]) + "\n")


# 2.1 The run config


def test_tiny_config_loads():
    cfg, data = load_config(TINY_CONFIG)
    assert data == TINY_CONFIG.read_bytes()
    assert cfg.model == "tiny"
    # Read from the config's folder, not from wherever the tests run.
    assert cfg.out_dir == (REPOSITORY_ROOT / "runs" / "o3" / "tiny").resolve()


def test_config_takes_a_whole_number_where_a_float_is_meant(tmp_path):
    path = tmp_path / "run.toml"
    write_config(path, "weight_decay", "weight_decay = 0")
    cfg, _ = load_config(path)
    assert type(cfg.weight_decay) is float


@pytest.mark.parametrize(
    ("line", "complaint"),
    [
        ("epochs = true", "wrong type for epochs"),  # a bool is not a count
        ("max_updates = 1.5", "wrong type for max_updates"),
        ("timers = 1", "wrong type for timers"),
        ("learning_rate = true", "wrong type for learning_rate"),
        ("epochs = 0", "epochs must be at least 1"),
        ("warmup_updates = -1", "warmup_updates can't be negative"),
        ("learning_rate = 0.0", "learning_rate must be a finite number above 0"),
        ("learning_rate = nan", "learning_rate must be a finite number above 0"),
        ("learning_rate = inf", "learning_rate must be a finite number above 0"),
        ("weight_decay = -0.1", "weight_decay must be a finite number, 0 or above"),
        ('method = "lora"', "method 'lora' isn't supported yet"),
        ('precision = "fp16"', "precision must be 'bf16' or 'fp32'"),
        ('model = "7b"', "no model pin '7b'"),
        ('device = "tpu"', "device 'tpu' isn't available"),
        # A misspelt key: swapped in for nothing, so it is one key too many.
        ("epoch = 1", "unknown keys ['epoch'], missing keys []"),
    ],
)
def test_config_refuses_bad_values(tmp_path, line, complaint):
    path = tmp_path / "run.toml"
    write_config(path, line.split(" = ")[0], line)
    with pytest.raises(ValueError, match=re.escape(complaint)):
        load_config(path)


def test_config_refuses_a_missing_key(tmp_path):
    path = tmp_path / "run.toml"
    write_config(path, "seed", "")
    with pytest.raises(ValueError, match=re.escape("missing keys ['seed']")):
        load_config(path)


# 2.2 Loading the model, and seeding


def test_tiny_model_loads_in_fp32_ready_to_train():
    model = load_for_training("tiny", vocab_size=50, seed=0, device="cpu")
    assert {p.dtype for p in model.parameters()} == {torch.float32}
    assert model.training


def test_pinned_model_is_loaded_in_fp32_ready_to_train(monkeypatch):
    # Stands in for the download: records what was asked for, and returns a
    # model in evaluation mode, as from_pretrained() does.
    asked = []

    def fake_load_model(pin, dtype):
        asked.append((pin, dtype))
        return build_tiny_model(vocab_size=50, seed=0).eval()

    monkeypatch.setattr(models, "load_model", fake_load_model)
    model = load_for_training("1.7b", vocab_size=50, seed=0, device="cpu")
    assert asked == [(Models.get("1.7b"), torch.float32)]
    assert model.training


def test_tiny_model_repeats_with_its_seed():
    first, same, other = (build_tiny_model(50, seed).lm_head.weight for seed in (0, 0, 1))
    assert torch.equal(first, same)
    assert not torch.equal(first, other)


def test_seed_everything_repeats_random_draws():
    def draws(seed):
        seed_everything(seed)
        return random.random(), torch.rand(3).tolist()

    assert draws(5) == draws(5)
    assert draws(5) != draws(6)


# 2.3 The forward pass


def test_answer_logits_score_the_token_before_each_graded_one(tiny, make_example):
    # Different lengths, so the first row is padded.
    batch = make_batch([make_example("ab", "c"), make_example("abcd", "ef")], pad_id=0)
    tensors = to_tensors(batch, "cpu")
    logits, targets = answer_logits(tiny, tensors)

    # Worked out one position at a time from the whole model's logits, with
    # none of answer_logits()'s slicing, so one shared mistake can't pass:
    # the token at t is predicted by the logits at t - 1.
    full = tiny(input_ids=tensors["input_ids"], attention_mask=tensors["attention_mask"]).logits
    graded = [
        (row, t) for row, mask in enumerate(batch.loss_mask) for t, is_graded in enumerate(mask) if is_graded
    ]
    assert len(graded) == 5  # c and its end token, then e, f and their end token
    assert targets.tolist() == [batch.input_ids[row][t] for row, t in graded]
    torch.testing.assert_close(logits, torch.stack([full[row, t - 1] for row, t in graded]))


def test_answer_logits_skip_ungraded_positions_and_the_cache(tiny, make_example):
    # The two memory savings don't change the result, so watch what each part
    # of the model is given and returns instead.
    head_inputs, body_outputs = [], []
    tiny.lm_head.register_forward_hook(lambda module, args, output: head_inputs.append(args[0]))
    tiny.model.register_forward_hook(lambda module, args, output: body_outputs.append(output))

    batch = make_batch([make_example("a long board", "c")], pad_id=0)
    answer_logits(tiny, to_tensors(batch, "cpu"))

    [states], [body] = head_inputs, body_outputs
    assert states.shape[0] == 2  # c and the end token, not the whole board
    assert body.past_key_values is None
