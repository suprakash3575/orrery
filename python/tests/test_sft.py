"""Tests for model loading, training and validation during supervised fine-tuning."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import random
import re
import subprocess
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

import pytest
import torch

from orrery.env_client import REPOSITORY_ROOT
from orrery.sft import models, movematch, train, validation
from orrery.sft.adamw import (
    clip_gradients,
    count_updates,
    lr_factor,
    make_optimizer,
    make_scheduler,
    total_grad_norm,
)
from orrery.sft.data import CURRENT_COUNTING, Example, make_batch
from orrery.sft.generate import Answer, generate_moves
from orrery.sft.loss import answer_logits, graded_tokens_count, summed_answer_loss
from orrery.sft.models import Models, build_tiny_model, load_for_training
from orrery.sft.movematch import count_matches, is_match
from orrery.sft.runs import runner
from orrery.sft.runs.run_result_writer import RunResultWriter
from orrery.sft.sequence import build_training_sequence
from orrery.sft.sft import seed_everything
from orrery.sft.sft_config import load_config, parse_config
from orrery.sft.tensors import to_tensors
from orrery.sft.timers import Timers
from orrery.sft.tokenizer import CONTEXT_TOKENS
from scripts import train_sft

if TYPE_CHECKING:
    from transformers import Qwen3ForCausalLM

TINY_CONFIG = REPOSITORY_ROOT / "configs" / "sft" / "tiny.toml"


def write_config(path: Path, key: str, line: str) -> None:
    """Write tiny.toml to path with one key's line swapped for another line."""

    kept = [row for row in TINY_CONFIG.read_text().splitlines() if row.partition("=")[0].strip() != key]
    path.write_text("\n".join([*kept, line]) + "\n")


# 2.1 The run config


def test_tiny_config_loads():
    cfg, data = load_config(TINY_CONFIG)
    assert data == TINY_CONFIG.read_bytes()
    assert cfg.model == "tiny"
    assert cfg.window == 1000
    assert cfg.max_grad_norm == 1.0
    reports = REPOSITORY_ROOT / "runs" / "datasets" / "teacher-v1" / "reports"
    assert cfg.train_report == (reports / "train" / "split-report.json").resolve()
    assert cfg.validation_report == (reports / "validation" / "split-report.json").resolve()
    # Read from the config's folder, not from wherever the tests run.
    assert cfg.out_dir == (REPOSITORY_ROOT / "runs" / "sft" / "tiny-001").resolve()


def test_trial_differs_from_run_1_only_in_its_limits():
    # The trial is only useful if it tests run 1's real settings. For example,
    # a smaller token_budget here could hide that run 1 runs out of memory.
    # parse_config, unlike load_config, works on a machine without CUDA.
    run_path = TINY_CONFIG.with_name("run-1.toml")
    trial_path = TINY_CONFIG.with_name("run-1-trial.toml")
    run = parse_config(run_path.read_bytes(), run_path)
    trial = parse_config(trial_path.read_bytes(), trial_path)

    changed = {name for name, value in vars(run).items() if getattr(trial, name) != value}
    assert changed == {"warmup_updates", "timers", "out_dir", "max_updates", "validation_limit"}


@pytest.mark.parametrize("seed", [-(2**63), 2**64 - 1])
def test_config_accepts_torch_seed_boundaries(tmp_path, seed):
    path = tmp_path / "run.toml"
    write_config(path, "seed", f"seed = {seed}")
    cfg, _ = load_config(path)
    assert cfg.seed == seed


def test_config_accepts_pinned_model(tmp_path):
    path = tmp_path / "run.toml"
    write_config(path, "model", 'model = "1.7b"')
    cfg, _ = load_config(path)
    assert cfg.model == "1.7b"


def test_config_preserves_absolute_paths(tmp_path):
    path = tmp_path / "run.toml"
    target = tmp_path / "output"
    write_config(path, "out_dir", f'out_dir = "{target.as_posix()}"')
    cfg, _ = load_config(path)
    assert cfg.out_dir == target.resolve()


def test_config_can_be_inspected_without_the_training_device(tmp_path, monkeypatch):
    path = tmp_path / "run.toml"
    write_config(path, "device", 'device = "cuda"')
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert parse_config(path.read_bytes(), path).device == "cuda"
    with pytest.raises(ValueError, match="device 'cuda' isn't available"):
        load_config(path)


def test_config_takes_a_whole_number_where_a_float_is_meant(tmp_path):
    path = tmp_path / "run.toml"
    write_config(path, "weight_decay", "weight_decay = 0")
    cfg, _ = load_config(path)
    assert type(cfg.weight_decay) is float


@pytest.mark.parametrize(
    ("line", "complaint"),
    [
        (f"seed = {-(2**63) - 1}", "seed must be between"),
        (f"seed = {2**64}", "seed must be between"),
        ('train_report = ""', "train_report must be a non-empty path"),
        ('out_dir = "   "', "out_dir must be a non-empty path"),
        ("validation_report = 1", "wrong type for validation_report"),
        ("learning_rate = " + "9" * 320, "learning_rate is too large for a float"),
        ("max_grad_norm = -1", "max_grad_norm must be a finite number"),
        ("max_grad_norm = nan", "max_grad_norm must be a finite number"),
        ("max_grad_norm = inf", "max_grad_norm must be a finite number"),
        ("weight_decay = nan", "weight_decay must be a finite number"),
        ("weight_decay = inf", "weight_decay must be a finite number"),
        ("epochs = true", "wrong type for epochs"),  # a bool is not a count
        ("max_updates = 1.5", "wrong type for max_updates"),
        ("timers = 1", "wrong type for timers"),
        ("learning_rate = true", "wrong type for learning_rate"),
        ("window = 0", "window must be at least 1"),
        ("epochs = 0", "epochs must be at least 1"),
        ("warmup_updates = -1", "warmup_updates can't be negative"),
        ("learning_rate = 0.0", "learning_rate must be a finite number above 0"),
        ("learning_rate = nan", "learning_rate must be a finite number above 0"),
        ("learning_rate = inf", "learning_rate must be a finite number above 0"),
        ("weight_decay = -0.1", "weight_decay must be a finite number, 0 or above"),
        ('method = "lora"', "method 'lora' isn't supported yet"),
        ('precision = "fp16"', "precision must be 'bf16' or 'fp32'"),
        ('model = "7b"', "no model pin '7b'"),
        ('device = "tpu"', "unknown device 'tpu'"),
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


def test_pinned_model_rejects_an_incompatible_architecture(monkeypatch):
    from transformers import AutoModelForCausalLM

    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", lambda *args, **kwargs: object())
    with pytest.raises(TypeError, match="expected Qwen3ForCausalLM"):
        models.load_model(Models.get("1.7b"), torch.float32)


def test_tiny_model_repeats_with_its_seed():
    first, same, other = (build_tiny_model(50, seed).lm_head.weight for seed in (0, 0, 1))
    assert torch.equal(first, same)
    assert not torch.equal(first, other)


def test_tiny_initialization_preserves_the_callers_random_state():
    before = torch.get_rng_state()
    build_tiny_model(50, seed=0)
    assert torch.equal(before, torch.get_rng_state())


def test_seed_everything_repeats_random_draws():
    def draws(seed):
        seed_everything(seed)
        return random.random(), torch.rand(3).tolist()

    assert draws(5) == draws(5)
    assert draws(5) != draws(6)


# 2.3 The forward pass


class AsciiTokenizer:
    """Keep token IDs small enough for a tiny vocabulary.

    Printable ASCII uses IDs 0 to 94, newline gets 95 and the end token gets 96.
    """

    name_or_path = "ascii-stand-in"
    _ids: ClassVar[dict[str, int]] = {chr(code): code - 32 for code in range(32, 127)}
    _ids["\n"] = len(_ids)
    eos_token_id = len(_ids)
    pad_token_id = 0

    def __len__(self) -> int:
        return len(self._ids) + 1

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return [self._ids[character] for character in text]

    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        characters = list(self._ids)
        return "".join(characters[i] for i in ids)


@pytest.fixture
def tiny() -> Qwen3ForCausalLM:
    """Each test gets its own model so gradients and hooks stay local."""

    return build_tiny_model(vocab_size=len(AsciiTokenizer()), seed=0)


def make_example(board: str, move: str) -> Example:
    sequence = build_training_sequence(AsciiTokenizer(), board, move)
    return Example(
        seed=0,
        seat=0,
        turn=0,
        input_ids=sequence.input_ids,
        first_answer_token=sequence.first_answer_token,
        board=board,
        move=move,
    )


def test_to_tensors_preserves_padded_rows_and_mask_types():
    batch = make_batch([make_example("a", "b"), make_example("long", "cd")], pad_id=0)
    tensors = to_tensors(batch, "cpu")
    assert tensors.input_ids.dtype == torch.long
    assert tensors.attention_mask.dtype == torch.long
    assert tensors.loss_mask.dtype == torch.bool
    assert tensors.input_ids.tolist() == batch.input_ids
    assert tensors.attention_mask.tolist() == batch.attention_mask
    assert tensors.loss_mask.tolist() == batch.loss_mask


def test_graded_tokens_match_the_targets_across_batches(tiny):
    # The first batch has two answers of different lengths and some padding.
    # Each answer includes one end token, even though it shares the padding ID.
    a = make_example("ab", "c")
    b = make_example("abcd", "ef")
    pad_id = AsciiTokenizer.eos_token_id
    batches = [make_batch([a, b], pad_id), make_batch([a], pad_id)]

    assert [batch.graded_tokens for batch in batches] == [5, 2]
    assert graded_tokens_count(batches) == 7
    assert graded_tokens_count([]) == 0
    for batch in batches:
        _, targets = answer_logits(tiny, to_tensors(batch, "cpu"))
        assert batch.graded_tokens == targets.numel()


def test_answer_logits_score_the_token_before_each_graded_one(tiny):
    # Different lengths, so the first row is padded.
    batch = make_batch([make_example("ab", "c"), make_example("abcd", "ef")], pad_id=0)
    tensors = to_tensors(batch, "cpu")
    logits, targets = answer_logits(tiny, tensors)

    # Worked out one position at a time from the whole model's logits, with
    # none of answer_logits()'s slicing, so one shared mistake can't pass:
    # the token at t is predicted by the logits at t - 1.
    full = tiny(input_ids=tensors.input_ids, attention_mask=tensors.attention_mask).logits
    graded = [
        (row, t) for row, mask in enumerate(batch.loss_mask) for t, is_graded in enumerate(mask) if is_graded
    ]
    assert len(graded) == 5  # c and its end token, then e, f and their end token
    assert targets.tolist() == [batch.input_ids[row][t] for row, t in graded]
    torch.testing.assert_close(logits, torch.stack([full[row, t - 1] for row, t in graded]))


def test_answer_logits_skip_ungraded_positions_and_the_cache(tiny):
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


def test_answer_only_loss_and_gradients_match_full_model(tiny):
    batch = make_batch([make_example("ab", "c"), make_example("abcd", "ef")], pad_id=0)
    tensors = to_tensors(batch, "cpu")

    # Qwen shifts labels internally to predict the next token. Its standard
    # loss ignores -100, so prompt and padding tokens contribute nothing.
    labels = tensors.input_ids.masked_fill(~tensors.loss_mask, -100)
    full_loss = tiny(
        input_ids=tensors.input_ids,
        attention_mask=tensors.attention_mask,
        labels=labels,
        use_cache=False,
    ).loss
    full_loss.backward()
    # Keep a separate copy in case the next pass reuses the gradient buffers.
    expected = {name: param.grad.clone() for name, param in tiny.named_parameters()}

    # Clear the model's references to the first gradients before the second
    # pass. Otherwise PyTorch would add the two sets of gradients together.
    tiny.zero_grad(set_to_none=True)
    logits, targets = answer_logits(tiny, tensors)
    loss_sum, count = summed_answer_loss(logits, targets)
    assert count == 5
    loss = loss_sum / count
    torch.testing.assert_close(loss, full_loss)
    loss.backward()
    for name, param in tiny.named_parameters():
        assert param.grad is not None, name
        torch.testing.assert_close(
            param.grad, expected[name], msg=lambda message, name=name: f"{name}: {message}"
        )


@pytest.fixture
def cfg():
    return load_config(TINY_CONFIG)[0]


def test_summed_answer_loss_rejects_empty_targets():
    with pytest.raises(ValueError, match="no graded"):
        summed_answer_loss(torch.empty(0, 2), torch.empty(0, dtype=torch.long))


def test_count_updates_respects_epochs_and_limit(cfg):
    examples = [make_example("ab", "c")] * 5
    cfg = replace(cfg, epochs=2, tokens_per_update=2 * examples[0].length)
    assert count_updates(examples, cfg) == 3
    assert count_updates(examples, replace(cfg, max_updates=0)) == 6


def test_schedule_warms_up_then_falls_to_zero():
    assert [lr_factor(i, 2, 6) for i in range(7)] == pytest.approx(
        [0.5, 1, 1, 0.85355339, 0.5, 0.14644661, 0]
    )
    assert lr_factor(0, 0, 6) == 1


def test_schedule_stays_at_zero_after_last_update():
    assert lr_factor(7, 2, 6) == 0
    assert lr_factor(10, 2, 6) == 0  # The cosine would otherwise reach its peak again.
    assert lr_factor(6, 8, 6) == 0  # The run ended during warm-up.


def test_accumulated_gradients_match_one_batch(tiny, cfg):
    a, b = make_example("ab", "c"), make_example("abcde", "fgh")

    # Compare before AdamW steps. Its first weight change can hide a
    # scaling error when the two gradients have the same sign.
    def gradients(groups):
        tiny.zero_grad(set_to_none=True)
        batches = [make_batch(group, pad_id=0) for group in groups]
        loss = train.accumulate_gradients(tiny, batches, cfg, Timers("cpu", enabled=False))
        # Clearing gradients in place must not overwrite the first result.
        return loss, [p.grad.clone() for p in tiny.parameters()]

    together = gradients([[a, b]])
    apart = gradients([[a], [b]])
    torch.testing.assert_close(together, apart, rtol=1e-4, atol=1e-6)


def test_loss_falls_on_two_examples(tiny, cfg):
    update = [make_example("ab", "c"), make_example("abcd", "ef")]
    cfg = replace(cfg, token_budget=update[1].length)
    optimizer = make_optimizer(tiny, cfg)
    # The cosine schedule spends about half the run below half the peak rate.
    steps = 40
    scheduler = make_scheduler(optimizer, cfg, total=steps)
    results = [
        train.train_one_update(
            tiny, optimizer, scheduler, update, 0, cfg, Timers("cpu", enabled=False), "test"
        )
        for _ in range(steps)
    ]
    first = results[0]
    assert first.real_tokens == sum(e.length for e in update)
    assert first.padding_tokens == 0
    assert first.graded_tokens == 5
    assert first.grad_norm > 0
    assert [r.learning_rate for r in results[:3]] == pytest.approx([0.0005, 0.001, 0.001])
    assert results[-1].loss < first.loss / 2
    assert all(p.grad is None for p in tiny.parameters())


def test_optimizer_weights_stay_fp32(tiny, cfg):
    cfg = replace(cfg, precision="bf16")
    optimizer = make_optimizer(tiny, cfg)
    scheduler = make_scheduler(optimizer, cfg, total=3)
    train.train_one_update(
        tiny, optimizer, scheduler, [make_example("ab", "c")], 0, cfg, Timers("cpu", enabled=False), "test"
    )
    assert all(p.dtype == torch.float32 for p in tiny.parameters())
    assert all(state["exp_avg"].dtype == torch.float32 for state in optimizer.state.values())


@pytest.mark.parametrize("bad", ["gradient", "loss"])
@pytest.mark.parametrize("limit", [0.0, 1.0])
def test_invalid_values_stop_before_the_step(tiny, cfg, monkeypatch, bad, limit):
    cfg = replace(cfg, max_grad_norm=limit)
    optimizer = make_optimizer(tiny, cfg)
    scheduler = make_scheduler(optimizer, cfg, total=3)

    def step():
        train.train_one_update(
            tiny,
            optimizer,
            scheduler,
            [make_example("ab", "c")],
            0,
            cfg,
            Timers("cpu", enabled=False),
            "test",
        )

    step()  # Give AdamW real history to protect.
    before = deepcopy((tiny.state_dict(), optimizer.state_dict(), scheduler.state_dict()))
    if bad == "gradient":
        tiny.lm_head.weight.register_hook(lambda grad: torch.full_like(grad, float("inf")))
    else:
        # Adding infinity changes the reported loss while keeping its gradient finite.
        def invalid_loss(logits, targets):
            loss, count = summed_answer_loss(logits, targets)
            return loss + float("inf"), count

        monkeypatch.setattr(train, "summed_answer_loss", invalid_loss)
    with pytest.raises(FloatingPointError, match="test: loss .*gradient norm"):
        step()
    assert all(p.grad is None for p in tiny.parameters())
    torch.testing.assert_close(
        (tiny.state_dict(), optimizer.state_dict(), scheduler.state_dict()), before, rtol=0, atol=0
    )


def test_missing_gradients_are_distinct_from_zero_gradients(tiny):
    with pytest.raises(RuntimeError, match="No gradients found"):
        total_grad_norm(tiny)
    with pytest.raises(RuntimeError, match="No gradients found"):
        clip_gradients(tiny, 1.0)

    weight = tiny.lm_head.weight
    weight.grad = torch.zeros_like(weight)
    assert total_grad_norm(tiny) == 0
    assert clip_gradients(tiny, 1.0) == 0


@pytest.mark.parametrize("limit", [0.0, 1.0, 1000.0])
def test_clipping_uses_the_whole_update_and_reports_original_norm(tiny, cfg, limit):
    update = [make_example("ab", "c"), make_example("abcd", "ef")]
    # Get the unmodified gradients from a single batch for comparison.
    train.accumulate_gradients(tiny, [make_batch(update, pad_id=0)], cfg, Timers("cpu", enabled=False))
    original = total_grad_norm(tiny)
    assert 1 < original < 1000
    scale = 1 / original if limit == 1 else 1
    expected = [p.grad * scale for p in tiny.parameters()]

    # Force two batches. Inspect the gradients just before AdamW uses them,
    # since the training step clears them immediately afterwards.
    cfg = replace(cfg, token_budget=update[1].length, max_grad_norm=limit)
    optimizer = make_optimizer(tiny, cfg)
    scheduler = make_scheduler(optimizer, cfg, total=3)
    observed = []

    def capture_gradients(optimizer, args, kwargs):
        observed.extend(p.grad.clone() for p in tiny.parameters())

    optimizer.register_step_pre_hook(capture_gradients)
    result = train.train_one_update(
        tiny, optimizer, scheduler, update, 0, cfg, Timers("cpu", enabled=False), "test"
    )
    assert result.grad_norm == pytest.approx(original, rel=1e-5)
    torch.testing.assert_close(observed, expected, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize(("limit", "operation"), [(1.0, "clip_gradients"), (0.0, "total_grad_norm")])
def test_optimizer_time_includes_gradient_measurement(tiny, cfg, monkeypatch, limit, operation):
    # Only the gradient operation advances this clock. Its two seconds
    # should appear in the optimizer phase even when clipping is disabled.
    now = 0.0
    measure = getattr(train, operation)

    def timed_measure(*args):
        nonlocal now
        now += 2.0
        return measure(*args)

    monkeypatch.setattr("orrery.sft.timers.perf_counter", lambda: now)
    monkeypatch.setattr(train, operation, timed_measure)
    cfg = replace(cfg, max_grad_norm=limit)
    optimizer = make_optimizer(tiny, cfg)
    scheduler = make_scheduler(optimizer, cfg, total=2)
    result = train.train_one_update(
        tiny, optimizer, scheduler, [make_example("ab", "c")], 0, cfg, Timers("cpu", enabled=True), "test"
    )
    assert result.seconds["optimizer"] == 2.0
    assert sum(result.seconds.values()) == 2.0


def test_update_times_all_phases_and_resets(tiny, cfg, monkeypatch):
    timer = Timers("cpu", enabled=True)
    readings = iter(range(100))
    monkeypatch.setattr("orrery.sft.timers.perf_counter", lambda: next(readings))
    optimizer = make_optimizer(tiny, cfg)
    scheduler = make_scheduler(optimizer, cfg, total=2)
    update = [make_example("ab", "c")]
    for _ in range(2):
        result = train.train_one_update(tiny, optimizer, scheduler, update, 0, cfg, timer, "test")
        assert result.seconds == dict.fromkeys(Timers.PHASES, 1.0)
    with timer.phase("forward"):
        pass
    assert timer.seconds["forward"] == 2.0
    assert result.seconds["forward"] == 1.0


@pytest.mark.parametrize("device", ["cuda:1", "mps"])
def test_timer_waits_before_each_reading_only_when_enabled(device, monkeypatch):
    events = []

    def wait(*args):
        events.append(("wait", args))

    def read():
        events.append("read")
        return 1.0

    monkeypatch.setattr(torch.cuda, "synchronize", wait)
    monkeypatch.setattr(torch.mps, "synchronize", wait)
    monkeypatch.setattr("orrery.sft.timers.perf_counter", read)
    timer = Timers(device, enabled=False)
    with timer.phase("forward"):
        events.append("work")
    assert events == ["work"]
    assert timer.seconds == dict.fromkeys(Timers.PHASES, 0.0)

    events.clear()
    with Timers(device, enabled=True).phase("forward"):
        events.append("work")
    sync = ("wait", (torch.device(device),) if device.startswith("cuda") else ())
    assert events == [sync, "read", "work", sync, "read"]


@pytest.mark.parametrize(
    ("answer", "move", "expected"),
    [
        (Answer("hold", stopped=True), "hold", True),
        (Answer("hold", stopped=False), "hold", False),  # no end token
        (Answer("2>5 4", stopped=True), "2>5 4", True),
        (Answer("2>5 3", stopped=True), "2>5 4", False),  # wrong ship count
        (Answer("2>5 4 ", stopped=True), "2>5 4", False),  # trailing space
    ],
)
def test_move_match_is_exact_text(answer, move, expected):
    assert is_match(answer, move) is expected


def test_count_matches_scores_a_missed_launch_against_both_totals():
    examples = [make_example("a", "hold"), make_example("b", "2>5 4")]
    score = count_matches(examples, [Answer("hold", True), Answer("hold", True)])
    assert score.overall_match_rate == 0.5
    assert score.launch_match_rate == 0.0


def test_count_matches_counts_each_board_once_even_with_multiple_launches():
    launches = "0>9 1\n3>7 11"
    examples = [make_example("a", launches), make_example("b", "2>5 4"), make_example("c", "hold")]
    # Board B has the right text but ran out of tokens before writing the end token.
    answers = [Answer(launches, True), Answer("2>5 4", False), Answer("hold", True)]
    score = count_matches(examples, answers)
    assert (score.matched_moves, score.total_moves) == (2, 3)
    assert (score.matched_teacher_launch_moves, score.teacher_launch_moves) == (1, 2)
    assert score.launch_match_rate == 0.5


def test_count_matches_rejects_empty_examples():
    with pytest.raises(ValueError, match="at least one example"):
        count_matches([], [])


@pytest.mark.parametrize("answer_count", [1, 3], ids=["missing-answer", "extra-answer"])
def test_count_matches_requires_one_answer_per_board(answer_count):
    examples = [make_example("a", "hold"), make_example("b", "hold")]
    with pytest.raises(ValueError):
        count_matches(examples, [Answer("hold", True)] * answer_count)


def test_launch_turn_match_leaves_out_holds():
    examples = [make_example("a", "hold"), make_example("b", "hold"), make_example("c", "2>5 4")]
    answers = [Answer("hold", True), Answer("hold", True), Answer("2>5 4", True)]
    m = count_matches(examples, answers)
    assert (m.matched_moves, m.total_moves) == (3, 3)
    assert (m.matched_teacher_launch_moves, m.teacher_launch_moves) == (1, 1)


def test_launch_match_rate_is_none_without_launch_turns():
    m = count_matches([make_example("a", "hold")], [Answer("hold", True)])
    assert m.overall_match_rate == 1.0
    assert m.launch_match_rate is None


def test_evaluate_move_match_rejects_zero_boards_per_call():
    with pytest.raises(ValueError, match="boards_per_call must be positive"):
        movematch.evaluate_move_match(None, None, [make_example("a", "hold")], cap=8, boards_per_call=0)


def test_evaluate_move_match_keeps_file_order_and_counts_teacher_launches(monkeypatch):
    groups = []

    def generate(model, tokenizer, boards, cap):
        groups.append(boards)
        assert cap == 8
        return [Answer("hold", True) for _ in boards]

    monkeypatch.setattr(movematch, "generate_moves", generate)
    examples = [make_example("z", "hold"), make_example("bb", "2>5 4"), make_example("a", "hold")]
    result = movematch.evaluate_move_match(None, None, examples, cap=8, boards_per_call=2)
    assert groups == [["z", "bb"], ["a"]]
    assert result.overall_match_rate == 2 / 3
    assert result.launch_match_rate == 0.0


# 2.9 Validation


def test_validation_rejects_empty_examples(cfg):
    with pytest.raises(ValueError, match="at least one example"):
        validation.ValidationData([], pad_id=0, cfg=cfg)


def test_validation_rejects_cap_that_leaves_no_room_for_end_token(cfg):
    examples = [make_example("a", "hold"), make_example("abc", "2>5 4")]
    with pytest.raises(ValueError, match="answer_cap is 5.*needs 6 tokens"):
        validation.ValidationData(examples, pad_id=0, cfg=replace(cfg, answer_cap=5))


def test_validation_checks_the_longest_prompt_against_the_answer_cap(cfg):
    examples = [make_example("a", "2>5 4"), make_example("ab", "hold")]
    # The second prompt is one token longer. Both fit at the limit,
    # but increasing the cap by one leaves room only for the first.
    cap = CONTEXT_TOKENS - examples[1].first_answer_token
    validation.ValidationData(examples, pad_id=0, cfg=replace(cfg, answer_cap=cap))
    with pytest.raises(ValueError, match="longest validation prompt.*answer_cap.*token limit"):
        validation.ValidationData(examples, pad_id=0, cfg=replace(cfg, answer_cap=cap + 1))


@pytest.mark.parametrize("cap", [6, 7])
def test_validation_weights_each_answer_token_equally(tiny, cfg, monkeypatch, cap):
    examples = [make_example("abc", "2>5 4"), make_example("a", "hold")]
    # Fit one row per batch. Loss sees the shorter row first, while
    # generation should still see both boards in their original order.
    cfg = replace(cfg, answer_cap=cap, token_budget=examples[0].length)
    data = validation.ValidationData(examples, pad_id=0, cfg=cfg)
    examples.clear()
    penalties = iter([10.0, 6.0])
    graded = []

    def loss(logits, targets):
        assert not tiny.training
        assert torch.is_inference_mode_enabled()
        graded.append(targets.numel())
        return torch.tensor(next(penalties)), targets.numel()

    def generate(model, tokenizer, boards, cap):
        assert boards == ["abc", "a"]
        assert cap == cfg.answer_cap
        return [Answer("2>5 4", True), Answer("hold", True)]

    monkeypatch.setattr(validation, "summed_answer_loss", loss)
    monkeypatch.setattr(movematch, "generate_moves", generate)
    tiny.eval()
    loss_value, matches = validation.evaluate(tiny, AsciiTokenizer(), data, where="epoch 1")
    assert graded == [5, 6]
    assert loss_value == pytest.approx(16 / 11)  # 5 hold tokens and 6 launch tokens, including both ends.
    assert matches == movematch.MoveMatchResult(
        matched_moves=2, total_moves=2, matched_teacher_launch_moves=1, teacher_launch_moves=1
    )
    assert not tiny.training


def test_validation_uses_bf16_for_loss_and_generation(tiny, cfg):
    cfg = replace(cfg, precision="bf16", answer_cap=5)
    data = validation.ValidationData([make_example("a", "hold")], pad_id=0, cfg=cfg)
    precisions = []

    def record_precision(module, inputs, output):
        precisions.append(output.dtype)

    # lm_head is the language model's final layer. A forward hook tells
    # PyTorch to call record_precision each time that layer produces scores.
    # For loss, one call scores h, o, l, d and the end token together.
    # To write its own move, the model makes at least one more call,
    # predicting one token at a time.
    with tiny.lm_head.register_forward_hook(record_precision):
        validation.evaluate(tiny, AsciiTokenizer(), data, where="epoch 1")

    assert len(precisions) >= 2
    assert all(dtype == torch.bfloat16 for dtype in precisions)


@pytest.mark.parametrize("was_training", [True, False])
def test_validation_restores_mode_when_move_match_fails(tiny, cfg, monkeypatch, was_training):
    data = validation.ValidationData([make_example("a", "hold")], pad_id=0, cfg=cfg)
    tiny.train(was_training)

    def fail(*args):
        assert not tiny.training
        assert torch.is_inference_mode_enabled()
        raise RuntimeError("generation failed")

    monkeypatch.setattr(validation, "evaluate_move_match", fail)
    with pytest.raises(RuntimeError, match="generation failed"):
        validation.evaluate(tiny, AsciiTokenizer(), data, where="epoch 1")
    assert tiny.training is was_training


def test_training_still_updates_after_validation(tiny, cfg):
    examples = [make_example("a", "hold")]
    data = validation.ValidationData(examples, pad_id=0, cfg=replace(cfg, answer_cap=5))
    before = tiny.lm_head.weight.detach().clone()
    loss, _ = validation.evaluate(tiny, AsciiTokenizer(), data, where="epoch 1")
    assert loss > 0
    assert tiny.training
    assert torch.equal(before, tiny.lm_head.weight)
    assert all(p.grad is None for p in tiny.parameters())

    optimizer = make_optimizer(tiny, cfg)
    scheduler = make_scheduler(optimizer, cfg, total=3)
    train.train_one_update(tiny, optimizer, scheduler, examples, 0, cfg, Timers("cpu", enabled=False), "test")
    assert not torch.equal(before, tiny.lm_head.weight)


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_validation_refuses_non_finite_loss(tiny, cfg, monkeypatch, bad):
    examples = [make_example("a", "hold")]
    data = validation.ValidationData(examples, pad_id=0, cfg=cfg)
    monkeypatch.setattr(validation, "summed_answer_loss", lambda logits, targets: (torch.tensor(bad), 1))
    with pytest.raises(FloatingPointError, match="epoch 7: validation loss"):
        validation.evaluate(tiny, None, data, where="epoch 7")
    assert tiny.training


def epoch_result(epoch=1, hits=15, loss=0.6, total=20, *, launch_hits=0, launches=0):
    return validation.EpochResult(
        epoch=epoch,
        validation_loss=loss,
        move_match_results=movematch.MoveMatchResult(
            matched_moves=hits,
            total_moves=total,
            matched_teacher_launch_moves=launch_hits,
            teacher_launch_moves=launches,
        ),
        train_seconds=3.0,
        real_tokens=600,
    )


def test_result_constructors_require_named_fields():
    # Even the first count must have a name so callers can't swap counts by position.
    with pytest.raises(TypeError):
        movematch.MoveMatchResult(15, total_moves=20, matched_teacher_launch_moves=3, teacher_launch_moves=5)
    with pytest.raises(TypeError):
        validation.EpochResult(
            1,
            validation_loss=0.6,
            move_match_results=epoch_result().move_match_results,
            train_seconds=3.0,
            real_tokens=600,
        )


def test_best_epoch_breaks_ties_by_loss_then_epoch():
    results = [
        epoch_result(1, 15, 0.8),
        epoch_result(2, 15, 0.6),
        epoch_result(3, 14, 0.4),
        epoch_result(4, 15, 0.6),
    ]
    assert validation.best_epoch(results[::-1]) is results[1]


@pytest.mark.parametrize("hits", [7, 8])
def test_best_epoch_rejects_different_validation_totals(hits):
    # Compare 15/20 against both a lower rate (7/10) and a higher one (8/10).
    results = [epoch_result(), epoch_result(2, hits, 0.9, total=10)]
    with pytest.raises(ValueError, match="epoch 2 has 10 validation moves, expected 20"):
        validation.best_epoch(results)


def test_best_epoch_rejects_different_teacher_launch_counts():
    first = epoch_result(1, hits=15, launch_hits=3, launches=5)
    second = epoch_result(2, hits=16, launch_hits=9, launches=12)
    with pytest.raises(ValueError, match="epoch 2 has 12 teacher launches, expected 5"):
        validation.best_epoch([first, second])


def test_best_epoch_allows_more_correct_launches_on_the_same_boards():
    first = epoch_result(1, hits=15, launch_hits=3, launches=5)
    second = epoch_result(2, hits=16, launch_hits=4, launches=5)
    assert validation.best_epoch([first, second]) is second


@pytest.mark.parametrize("hits", [14, 15, 16])
def test_best_epoch_rejects_duplicate_epoch_numbers(hits):
    # The repeated epoch is separated from the first by a better result.
    results = [epoch_result(1), epoch_result(3, hits=17), epoch_result(1, hits=hits)]
    with pytest.raises(ValueError, match="duplicate epoch number 1"):
        validation.best_epoch(results)


@pytest.mark.parametrize(
    ("hits", "launch_hits", "launches", "message"),
    [
        (15, 0, -1, "teacher launches"),
        (15, 0, 21, "teacher launches"),
        (15, -1, 3, "launch matches"),
        (15, 9, 3, "launch matches"),
        (5, 6, 10, "hold matches"),  # Six launch matches cannot fit in five total matches.
        (15, 0, 10, "hold matches"),  # Only ten boards were holds.
    ],
)
def test_best_epoch_rejects_impossible_move_counts(hits, launch_hits, launches, message):
    result = epoch_result(hits=hits, launch_hits=launch_hits, launches=launches)
    # Check that best_epoch() raises ValueError for the expected reason.
    # For example, 9 matches on 3 launch turns must mention "launch matches".
    with pytest.raises(ValueError, match=message):
        validation.best_epoch([result])


@pytest.mark.parametrize("launch_hits", [5, 10])
def test_best_epoch_accepts_valid_launch_and_hold_counts(launch_hits):
    # With ten launches and ten holds, 15 matches need at least five of each.
    result = epoch_result(hits=15, launch_hits=launch_hits, launches=10)
    assert validation.best_epoch([result]) is result


def test_best_epoch_accepts_one_result_with_zero_matches():
    only = epoch_result(hits=0)
    assert validation.best_epoch([only]) is only


def test_best_epoch_rejects_empty_results():
    with pytest.raises(ValueError, match="at least one result"):
        validation.best_epoch([])


@pytest.mark.parametrize(
    ("invalid", "message"),
    [
        (epoch_result(epoch=0), "start at 1"),
        (epoch_result(total=0, hits=0), "at least one validation move"),
        (epoch_result(hits=-1), "exact matches"),
        (epoch_result(hits=21), "exact matches"),
        (epoch_result(loss=-0.1), "negative validation loss"),
    ],
)
def test_best_epoch_rejects_invalid_result(invalid, message):
    with pytest.raises(ValueError, match=message):
        validation.best_epoch([invalid])


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_best_epoch_rejects_non_finite_loss_even_when_match_rates_differ(bad):
    with pytest.raises(FloatingPointError, match="epoch 2 validation loss"):
        validation.best_epoch([epoch_result(), epoch_result(2, 20, bad)])


# 2.10 Run supervised fine-tuning and record the results


@pytest.mark.parametrize(
    ("train_n", "val_n", "updates", "warmup", "message"),
    [
        (0, 1, 0, 0, "train split"),
        (1, 0, 1, 0, "validation split"),
        (1, 1, 0, 0, "no updates"),
        (1, 1, 3, 3, "warmup_updates"),
        (1, 1, 3, 4, "warmup_updates"),
    ],
)
def test_pre_run_validation_rejects_unusable_runs(cfg, train_n, val_n, updates, warmup, message):
    examples = [make_example("a", "hold")]
    with pytest.raises(ValueError, match=message):
        runner.pre_run_validation(
            examples * train_n, examples * val_n, updates, replace(cfg, warmup_updates=warmup)
        )


def test_pre_run_validation_rejects_oversized_training_example(cfg):
    examples = [make_example("a", "hold")]
    with pytest.raises(ValueError, match="token_budget"):
        runner.pre_run_validation(examples, examples, 3, replace(cfg, token_budget=1))


def test_spread_sample_reaches_every_part_of_the_file():
    # Three games of four boards. The first three boards would all be game 0.
    examples = [
        replace(make_example("a", "hold"), seed=game, turn=turn) for game in range(3) for turn in range(4)
    ]
    assert [e.seed for e in runner.spread_sample(examples, 3)] == [0, 1, 2]
    # 12 boards and a limit of 5 give positions 0, 2, 4, 7 and 9.
    assert runner.spread_sample(examples, 5) == [examples[i] for i in (0, 2, 4, 7, 9)]


@pytest.mark.parametrize("limit", [0, 2, 3])
def test_spread_sample_keeps_every_example_when_the_limit_allows(limit):
    examples = [make_example("a", "hold"), make_example("b", "hold")]
    assert runner.spread_sample(examples, limit) == examples


def write_runner_split(root, split, moves):
    """Two checked splits can both contain a run named v2."""
    folder = root / split
    folder.mkdir()
    rows = [
        {"seed": 1 if split == "train" else 2, "seat": 0, "turn": turn, "board": "a", "move": move}
        for turn, move in enumerate(moves)
    ]
    data = "".join(json.dumps(row) + "\n" for row in rows).encode()
    (folder / "examples.jsonl").write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    check = {"passed": True, "split": split, "examples_sha256": digest}
    (folder / "check-report.json").write_text(json.dumps(check))
    entry = {"name": "v2", "directory": str(folder), "examples_sha256": digest}
    report = {"passed": True, "split": split, "runs": [entry], **CURRENT_COUNTING}
    (folder / "split-report.json").write_text(json.dumps(report))


@pytest.mark.parametrize("backend", ["cpu", "mps"])
def test_describe_device_records_the_mac_chip(monkeypatch, backend):
    monkeypatch.setattr(runner.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(runner.platform, "processor", lambda: "arm64")
    monkeypatch.setattr(runner.subprocess, "check_output", lambda *args, **kwargs: "Apple M5\n")
    assert runner.describe_device(backend) == runner.DeviceInfo(backend=backend, name="Apple M5")


def test_describe_device_records_cuda_and_driver_versions(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "Test GPU")
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(runner.subprocess, "check_output", lambda *args, **kwargs: "580.65\n")
    assert runner.describe_device("cuda") == runner.CudaDeviceInfo(
        backend="cuda", name="Test GPU", cuda="13.0", driver="580.65"
    )


@pytest.mark.parametrize(
    "error",
    [FileNotFoundError(), subprocess.CalledProcessError(1, "sysctl"), subprocess.TimeoutExpired("sysctl", 5)],
)
def test_describe_device_falls_back_to_mac_architecture(monkeypatch, error):
    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(runner.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(runner.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(runner.subprocess, "check_output", fail)
    assert runner.describe_device("mps").name == "arm64"


@pytest.mark.parametrize("output", ["", "580.65\n580.65\n"])
def test_describe_device_handles_empty_or_repeated_driver_output(monkeypatch, output):
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "Test GPU")
    monkeypatch.setattr(runner.subprocess, "check_output", lambda *args, **kwargs: output)
    device = runner.describe_device("cuda")
    assert device.name == "Test GPU"
    assert device.driver == ("580.65" if output else None)


@pytest.fixture
def runner_config(tmp_path, monkeypatch):
    write_runner_split(tmp_path, "train", ["hold", "2>5 4"])
    write_runner_split(tmp_path, "validation", ["hold", "3>7 1"])
    monkeypatch.setattr(runner, "load_tokenizer", AsciiTokenizer)
    monkeypatch.setattr(
        runner, "describe_device", lambda device: runner.DeviceInfo(backend=device, name="test CPU")
    )

    def configure(**changes):
        # Each example has 13 or 14 tokens, so 14 tokens per update gives
        # two updates per epoch. The third update starts a second epoch.
        values = {
            "train_report": "train/split-report.json",
            "validation_report": "validation/split-report.json",
            "out_dir": "tiny",
            "epochs": 2,
            "tokens_per_update": 14,
            "answer_cap": 6,
            "validation_limit": 1,
            **changes,
        }
        text = TINY_CONFIG.read_text()
        for key, value in values.items():
            text = re.sub(rf"^{key} = .*", f"{key} = {json.dumps(value)}", text, flags=re.MULTILINE)
        path = tmp_path / "tiny.toml"
        path.write_text(text)
        return path

    return configure


def read_rows(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def test_runner_records_a_partial_final_epoch_and_protects_results(runner_config, tmp_path, capsys, caplog):
    caplog.set_level(logging.INFO, logger="orrery.sft")
    path = runner_config()
    args = ["--config", str(path)]
    assert train_sft.main(args) == 0
    # The console counts completed updates across epochs. The CSV keeps
    # the zero-based update number used by the learning rate schedule.
    progress = [line.split(" | Loss")[0] for line in caplog.messages if " | Completed " in line]
    assert progress == [
        "Epoch 1/2 | Completed 1/3 updates",
        "Epoch 1/2 | Completed 2/3 updates",
        "Epoch 2/2 | Completed 3/3 updates",
    ]
    assert "Epoch 2/2 | Validation loss" in caplog.text
    assert "Generated validation moves for 1/1 boards" in caplog.messages
    output = tmp_path / "tiny"
    files = {p.name: p.read_bytes() for p in output.iterdir() if p.is_file()}
    assert set(files) == {
        "updates.csv",
        "timings.csv",
        "epochs.csv",
        "manifest.json",
        "best.json",
        "status.json",
    }
    assert json.loads(files["status.json"]) == {"state": "completed", "error": None}

    updates = read_rows(output / "updates.csv")
    assert [(row["epoch"], row["update"]) for row in updates] == [("1", "0"), ("1", "1"), ("2", "2")]
    assert [float(row["learning_rate"]) for row in updates] == pytest.approx([0.0005, 0.001, 0.001])
    timings = read_rows(output / "timings.csv")
    assert [row["update"] for row in timings] == ["0", "1", "2"]
    assert all(float(row[phase]) >= 0 for row in timings for phase in Timers.PHASES)

    # Epoch 0 is the score before training, so it has no training speed.
    start, *epochs = read_rows(output / "epochs.csv")
    assert start["epoch"] == "0"
    assert start["examples"] == "1"
    assert float(start["validation_loss"]) > 0
    assert (start["train_seconds"], start["real_tokens_per_second"]) == ("", "")
    assert [row["epoch"] for row in epochs] == ["1", "2"]
    for row in epochs:
        assert row["examples"] == "1"
        assert row["teacher_launch_move_match_rate"] == ""  # The first validation move is a hold.
        tokens = sum(int(u["real_tokens"]) for u in updates if u["epoch"] == row["epoch"])
        assert float(row["real_tokens_per_second"]) == pytest.approx(tokens / float(row["train_seconds"]))

    best = json.loads(files["best.json"])
    assert best["teacher_launch_move_match_rate"] is None
    # Both files must use the same name for the same score.
    assert float(epochs[best["epoch"] - 1]["move_match_rate"]) == best["move_match_rate"]
    assert f"best epoch {best['epoch']}" in capsys.readouterr().out
    manifest = json.loads(files["manifest.json"])
    assert manifest["config_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert manifest["device"] == {"backend": "cpu", "name": "test CPU"}
    assert manifest["planned_updates"] == len(updates)
    for split in ("train", "validation"):
        report = (tmp_path / split / "split-report.json").read_bytes()
        examples = (tmp_path / split / "examples.jsonl").read_bytes()
        assert manifest["split_reports"][split] == hashlib.sha256(report).hexdigest()
        assert manifest["examples_sha256"][f"{split}/v2"] == hashlib.sha256(examples).hexdigest()

    assert train_sft.main(args) == 1
    assert str(output) in capsys.readouterr().err
    assert files == {p.name: p.read_bytes() for p in output.iterdir() if p.is_file()}


@pytest.mark.parametrize("missing", ["git", "checkout"])
def test_runner_finishes_without_git_metadata(runner_config, monkeypatch, tmp_path, missing):
    if missing == "git":
        # Keep the checkout but give the runner an empty command search path.
        monkeypatch.setenv("PATH", str(tmp_path))
    else:
        # A source copy on a training machine can have no .git directory.
        monkeypatch.setattr(runner, "REPOSITORY_ROOT", tmp_path)

    cfg, raw = load_config(runner_config(max_updates=1, warmup_updates=0))
    best = runner.run(cfg, raw)
    manifest = json.loads((cfg.out_dir / "manifest.json").read_text())
    assert manifest["commit"] is None
    assert manifest["uncommitted_changes"] is None
    assert manifest["untracked_source_files"] is None
    assert manifest["config_sha256"] == hashlib.sha256(raw).hexdigest()
    assert best.epoch == 1


def test_runner_keeps_earlier_best_epoch_and_skips_disabled_timings(runner_config, monkeypatch):
    cfg, raw = load_config(runner_config(max_updates=0, validation_limit=0, timers=False))
    calls = []

    def evaluate(model, tokenizer, data, *, where):
        calls.append((data, where))
        # Epoch 1 copies both moves. Epoch 2 misses the one launch.
        launch_hits = 1 if where == "epoch 1" else 0
        return 0.5, movematch.MoveMatchResult(
            matched_moves=1 + launch_hits,
            total_moves=2,
            matched_teacher_launch_moves=launch_hits,
            teacher_launch_moves=1,
        )

    monkeypatch.setattr(runner, "evaluate", evaluate)
    best = runner.run(cfg, raw)
    assert [where for _, where in calls] == ["before training", "epoch 1", "epoch 2"]
    # Every score uses the same boards, so the scores can be compared.
    assert calls[0][0] is calls[1][0] is calls[2][0]
    assert best.epoch == 1
    assert json.loads((cfg.out_dir / "best.json").read_text())["epoch"] == 1
    assert len(read_rows(cfg.out_dir / "updates.csv")) == 4
    assert (cfg.out_dir / "timings.csv").read_text().splitlines() == [",".join(("update", *Timers.PHASES))]


@pytest.mark.parametrize("split", ["train", "validation"])
def test_runner_can_retry_after_fixing_a_stale_report(runner_config, tmp_path, capsys, split):
    args = ["--config", str(runner_config(max_updates=1, warmup_updates=0))]
    path = tmp_path / split / "split-report.json"
    original = path.read_bytes()
    report = json.loads(original)
    report["runs"][0]["directory"] = str(tmp_path / "old-checkout")
    path.write_text(json.dumps(report))

    assert train_sft.main(args) == 1
    assert "old-checkout" in capsys.readouterr().err
    assert not (tmp_path / "tiny").exists()

    # Only the report changes. The same command can still claim the output folder.
    path.write_bytes(original)
    assert train_sft.main(args) == 0
    assert (tmp_path / "tiny" / "best.json").is_file()


def test_runner_rejects_warmup_before_loading_weights(runner_config, monkeypatch, capsys):
    def unexpected_load(*args):
        pytest.fail("invalid settings must fail before loading the model")

    monkeypatch.setattr(runner, "load_for_training", unexpected_load)
    assert train_sft.main(["--config", str(runner_config(warmup_updates=3))]) == 1
    assert "warmup_updates" in capsys.readouterr().err


def test_runner_can_retry_after_fixing_settings(runner_config, tmp_path):
    assert train_sft.main(["--config", str(runner_config(warmup_updates=3))]) == 1
    assert not (tmp_path / "tiny").exists()
    # The corrected settings keep the same out_dir.
    assert train_sft.main(["--config", str(runner_config(warmup_updates=2))]) == 0
    assert (tmp_path / "tiny" / "best.json").is_file()


def test_runner_can_retry_after_the_model_fails_to_load(runner_config, tmp_path, monkeypatch):
    def fail(*args):
        raise OSError("download failed")

    args = ["--config", str(runner_config())]
    with monkeypatch.context() as patch:
        patch.setattr(runner, "load_for_training", fail)
        assert train_sft.main(args) == 1
    assert not (tmp_path / "tiny").exists()
    assert train_sft.main(args) == 0


def test_runner_refuses_a_used_folder_before_loading(runner_config, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(runner, "load_tokenizer", lambda: pytest.fail("must refuse before loading"))
    (tmp_path / "tiny").mkdir()
    assert train_sft.main(["--config", str(runner_config())]) == 1
    assert "choose a new out_dir" in capsys.readouterr().err


def test_failed_run_keeps_its_best_epoch_but_is_marked_failed(runner_config, monkeypatch):
    cfg, raw = load_config(runner_config(max_updates=0))
    original = runner.evaluate
    states = []

    def fail_in_epoch_2(*args, where):
        if where != "before training":
            states.append(json.loads((cfg.out_dir / "status.json").read_text())["state"])
        if where == "epoch 2":
            raise FloatingPointError("bad loss")
        return original(*args, where=where)

    monkeypatch.setattr(runner, "evaluate", fail_in_epoch_2)
    with pytest.raises(FloatingPointError, match="bad loss"):
        runner.run(cfg, raw)
    assert states == ["running", "running"]
    # best.json alone looks like a finished run. Only the status tells them apart.
    assert json.loads((cfg.out_dir / "best.json").read_text())["epoch"] == 1
    status = json.loads((cfg.out_dir / "status.json").read_text())
    assert status == {"state": "failed", "error": "FloatingPointError: bad loss"}


def make_match_result(hits):
    """A validation score of hits out of 4 boards, none of them launches."""
    return movematch.MoveMatchResult(
        matched_moves=hits, total_moves=4, matched_teacher_launch_moves=0, teacher_launch_moves=0
    )


@pytest.mark.parametrize(("hits", "expected"), [((3, 1), 1), ((1, 3), 2)])
def test_runner_keeps_only_the_best_epochs_weights(runner_config, monkeypatch, hits, expected):
    cfg, raw = load_config(runner_config(max_updates=0))
    seen = {}

    def evaluate(model, tokenizer, data, *, where):
        # Copy the weights now, because later updates change them in place.
        seen[where] = {name: value.clone() for name, value in model.state_dict().items()}
        scores = {"before training": 0, "epoch 1": hits[0], "epoch 2": hits[1]}
        return 0.5, make_match_result(scores[where])

    monkeypatch.setattr(runner, "evaluate", evaluate)
    assert runner.run(cfg, raw).epoch == expected

    # The losing epoch's folder must be gone, or never have been written.
    assert [p.name for p in (cfg.out_dir / "weights").iterdir()] == [f"epoch-{expected}"]
    best = json.loads((cfg.out_dir / "best.json").read_text())
    assert best["weights"] == f"weights/epoch-{expected}"

    # Compare the numbers too: a folder with the right name could still hold
    # the other epoch's weights.
    saved = models.load_trained_model(cfg.out_dir / best["weights"], "cpu").state_dict()
    other = seen[f"epoch {3 - expected}"]
    assert saved.keys() == seen[f"epoch {expected}"].keys()
    assert all(torch.equal(saved[name], value) for name, value in seen[f"epoch {expected}"].items())
    assert any(not torch.equal(saved[name], value) for name, value in other.items())


def test_failed_save_keeps_the_previous_best_weights(runner_config, monkeypatch):
    from transformers import Qwen3ForCausalLM

    cfg, raw = load_config(runner_config(max_updates=0))
    scores = {"before training": 0, "epoch 1": 1, "epoch 2": 3}
    monkeypatch.setattr(runner, "evaluate", lambda *args, where: (0.5, make_match_result(scores[where])))
    original = Qwen3ForCausalLM.save_pretrained

    def fill_the_disk_in_epoch_2(model, folder):
        original(model, folder)
        if folder.name.startswith("epoch-2"):
            raise OSError("disk full")

    monkeypatch.setattr(Qwen3ForCausalLM, "save_pretrained", fill_the_disk_in_epoch_2)
    with pytest.raises(OSError, match="disk full"):
        runner.run(cfg, raw)

    # Epoch 2 scored higher, but best.json must keep naming weights that exist.
    best = json.loads((cfg.out_dir / "best.json").read_text())
    assert best["epoch"] == 1
    models.load_trained_model(cfg.out_dir / best["weights"], "cpu")
    assert not (cfg.out_dir / "weights" / "epoch-2").exists()


def test_reloaded_model_writes_the_same_moves(tiny, tmp_path):
    boards = ["planet 3 mine 20", "planet 7 enemy 4 ships"]
    tokenizer = AsciiTokenizer()
    with RunResultWriter(tmp_path / "run", timers=False) as writer:
        folder = writer.save_weights(1, tiny)
    loaded = models.load_trained_model(folder, "cpu")

    assert not loaded.training
    assert {value.dtype for value in loaded.state_dict().values()} == {torch.float32}
    tiny.eval()
    before = generate_moves(tiny, tokenizer, boards, cap=12)
    assert generate_moves(loaded, tokenizer, boards, cap=12) == before


def test_loading_names_the_missing_folder(tmp_path):
    with pytest.raises(FileNotFoundError, match="no saved weights at .*epoch-9"):
        models.load_trained_model(tmp_path / "epoch-9", "cpu")


def test_broken_validation_stops_the_run_before_training(runner_config, tmp_path, monkeypatch):
    def out_of_memory(*args, where):
        raise torch.OutOfMemoryError(where)

    args = ["--config", str(runner_config())]
    with monkeypatch.context() as patch:
        patch.setattr(runner, "evaluate", out_of_memory)
        patch.setattr(
            runner, "train_one_update", lambda *a, **k: pytest.fail("must validate before training")
        )
        with pytest.raises(torch.OutOfMemoryError, match="before training"):
            train_sft.main(args)
    # No folder was claimed, so the same command works once validation does.
    assert not (tmp_path / "tiny").exists()
    assert train_sft.main(args) == 0


def test_early_validation_does_not_change_training(runner_config, tmp_path, monkeypatch):
    assert train_sft.main(["--config", str(runner_config(out_dir="with"))]) == 0
    original = runner.evaluate

    def skip_early_validation(*args, where):
        if where == "before training":
            return 0.5, movematch.MoveMatchResult(
                total_moves=1, matched_moves=0, teacher_launch_moves=0, matched_teacher_launch_moves=0
            )
        return original(*args, where=where)

    monkeypatch.setattr(runner, "evaluate", skip_early_validation)
    assert train_sft.main(["--config", str(runner_config(out_dir="without"))]) == 0
    for name in ("updates.csv", "best.json"):
        assert (tmp_path / "with" / name).read_bytes() == (tmp_path / "without" / name).read_bytes()


def test_unexpected_value_error_during_training_keeps_its_traceback(runner_config, monkeypatch):
    def bug(*args, **kwargs):
        raise ValueError("a bug")

    monkeypatch.setattr(runner, "train_one_update", bug)
    with pytest.raises(ValueError, match="a bug"):
        train_sft.main(["--config", str(runner_config())])


def test_small_answer_cap_is_refused_in_one_line(runner_config, tmp_path, capsys):
    assert train_sft.main(["--config", str(runner_config(answer_cap=1))]) == 1
    assert "train_sft: answer_cap is 1" in capsys.readouterr().err
    assert not (tmp_path / "tiny").exists()


def test_failed_update_reports_both_ways_of_counting(runner_config, monkeypatch, capsys):
    def fail(*args, where):
        raise FloatingPointError(where)

    monkeypatch.setattr(runner, "train_one_update", fail)
    assert train_sft.main(["--config", str(runner_config())]) == 1
    assert "epoch 1, update 0 (number 1 of 3)" in capsys.readouterr().err


def test_describe_git_separates_edits_from_untracked_files(tmp_path, monkeypatch):
    def git(*args):
        settings = ("-c", "user.name=Test", "-c", "user.email=test@example.com", "-c", "commit.gpgsign=false")
        subprocess.run(["git", *settings, *args], cwd=tmp_path, check=True, capture_output=True)

    source = tmp_path / "python" / "orrery"
    source.mkdir(parents=True)
    tracked = source / "tracked.py"
    tracked.write_text("x = 1\n")
    git("init")
    git("add", ".")
    git("commit", "-m", "start")
    monkeypatch.setattr(runner, "REPOSITORY_ROOT", tmp_path)

    # A note can't change training, so the code still matches the commit.
    (tmp_path / "notes.md").write_text("a note\n")
    state = runner.describe_git()
    assert len(state["commit"]) == 40
    assert state["uncommitted_changes"] is False
    assert state["untracked_source_files"] == []

    # A new module can change training, so it is listed by name.
    (source / "new_loss.py").write_text("y = 2\n")
    state = runner.describe_git()
    assert state["uncommitted_changes"] is False
    assert state["untracked_source_files"] == ["python/orrery/new_loss.py"]

    tracked.write_text("x = 3\n")
    assert runner.describe_git()["uncommitted_changes"] is True


def test_run_result_writer_closes_files_if_opening_a_later_file_fails(tmp_path, monkeypatch):
    opened = []
    original = Path.open

    def open_file(path, *args, **kwargs):
        if path.name == "epochs.csv":
            raise OSError("cannot open epochs")
        file = original(path, *args, **kwargs)
        opened.append(file)
        return file

    monkeypatch.setattr(Path, "open", open_file)
    with pytest.raises(OSError, match="cannot open epochs"), RunResultWriter(tmp_path / "tiny", timers=False):
        pytest.fail("a partial set of files cannot start a run")
    assert len(opened) == 2
    assert all(file.closed for file in opened)
