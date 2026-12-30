"""Ask the model to write a move from the board alone.

The model writes one piece of text (a token) at a time. The tokenizer
gives each token a number called its ID. Suppose 7 means "hold" and 8
means "end". The model first reads the board and picks 7. Then it sees
its own "hold" and picks 8. We return Answer("hold", stopped=True).
"""

from dataclasses import dataclass
from typing import Any

import torch

from .sequence import build_prompt_ids
from .tokenizer import CONTEXT_TOKENS


@dataclass(frozen=True)
class Answer:
    """What the model wrote for one board, even if it ran out of room."""

    text: str  # Move text with the final end token removed.
    stopped: bool  # True if the model chose to end the move before or at the limit.


def fits(prompt_tokens: int, cap: int) -> bool:
    """Can the model fit the prompt and the full answer cap in its context?"""
    # O2 reserves a quarter of the context when checking training examples.
    # Generation can use that space because the answer may be longer than
    # the teacher's move, including its end token.
    return prompt_tokens + cap <= CONTEXT_TOKENS


def generate_moves(model: Any, tokenizer: Any, boards: list[str], cap: int) -> list[Answer]:
    """Generate one answer per board and return the answers in the same order as the boards.

    Call model.eval() before generate_moves() to turn off training-only
    behaviour such as dropout, which randomly switches off parts of the model.

    Each board gets up to cap predictions, including the end token.
    With the example above, a cap of 1 gives [7] and a cap of 2 gives
    [7, 8]. Both read "hold", but only the second answer is complete.
    """
    if cap < 1:
        raise ValueError("cap must be positive")

    if not boards:
        return []

    # EOS means "end of sequence". We need its ID to recognize a finished move.
    eos = tokenizer.eos_token_id
    if eos is None:
        raise ValueError("tokenizer has no end token")

    # Padding fills empty spaces beside shorter boards. We can reuse the end
    # token here because only a newly predicted token can finish a move.
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos
    vocab = len(tokenizer)
    device = next(model.parameters()).device

    # A prompt is the board plus the same separator used in training.
    # Check every board up front so an oversized one can't silently drop
    # out of the score or shift the answers that follow it.
    prompts = [build_prompt_ids(tokenizer, board) for board in boards]
    for i, prompt in enumerate(prompts):
        if not fits(len(prompt), cap):
            raise ValueError(
                f"board {i}: {len(prompt):,} prompt tokens plus a {cap}-token cap "
                f"is over the {CONTEXT_TOKENS:,}-token limit"
            )

    # Board A's prompt is [5, 6] and B's is [2, 4, 6]. Both rows need
    # room for the longest prompt, so width = max(2, 3) = 3.
    width = max(len(p) for p in prompts)

    # Pad A on the left so both rows end with a real token. If pad is 0,
    # [[5, 6], [2, 4, 6]] -> [[0, 5, 6], [2, 4, 6]].
    input_ids = torch.tensor([[pad] * (width - len(p)) + p for p in prompts], device=device)

    # The mask tells the model to ignore padding (0) and read real tokens (1).
    # A has one filler and B has none, so the mask is [[0, 1, 1], [1, 1, 1]].
    attention_mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts], device=device)

    # Start each board's first real token at position 0, even with padding.
    # cumsum counts real tokens so far: [[0, 1, 2], [1, 2, 3]]
    # Subtract 1 to start at zero:     [[-1, 0, 1], [0, 1, 2]]
    # Clamp A's filler position to 0:  [[0, 0, 1], [0, 1, 2]]
    position_ids = (attention_mask.cumsum(-1) - 1).clamp(min=0)

    # Two boards start with separate answers [[], []] and flags [False, False].
    # That lets one board finish while the other keeps writing.
    written: list[list[int]] = [[] for _ in boards]
    done = [False] * len(boards)
    next_input, cache = input_ids, None
    # We're only asking for predictions. PyTorch can skip keeping the
    # extra information it would need to adjust the model's weights.
    with torch.inference_mode():
        for _ in range(cap):
            # The model gets the weights from its training phase, since the same model is used for both training and validation.
            # The weights are stored in memory.
            out = model(
                input_ids=next_input,
                attention_mask=attention_mask,
                position_ids=position_ids,
                # On the first call, cache is None and the model reads the
                # whole prompt. Later calls reuse the attention keys and
                # values (KV) computed for earlier tokens, so the model
                # only needs the newest token as input.
                cache=cache,
                use_cache=True,
                # We only need scores for what comes next. Computing scores
                # at every earlier position can cost gigabytes on a long board.
                logits_to_keep=1,
            )
            # After choosing "hold", we can send just ID 7 on the next call.
            cache = out.cache

            # Logits are scores for possible next tokens. Qwen also scores
            # some IDs with no text, so keep only IDs the tokenizer knows.
            # Picking the highest score each time is called greedy decoding.
            # For scores [2, 5, 1], argmax returns ID 1, where the 5 sits.
            logits = out.logits[:, -1, :vocab]
            token = logits.argmax(-1)

            for row, t in enumerate(token.tolist()):
                # The model still predicts for every row. Once a row ends,
                # ignore later guesses so its answer stays exactly as written.
                if not done[row]:
                    written[row].append(t)
                    done[row] = t == eos
            if all(done):
                break

            # Board A has 2 real tokens and board B has 3. They just picked
            # IDs 7 and 3. Give each board its own row: [7, 3] -> [[7], [3]].
            next_input = token.unsqueeze(-1)

            # Append 1 to make each new token visible. A's padding stays hidden.
            # [[0, 1, 1], [1, 1, 1]] -> [[0, 1, 1, 1], [1, 1, 1, 1]]
            attention_mask = torch.cat([attention_mask, torch.ones_like(next_input)], dim=-1)

            # Take the last position in each row and add 1 for the new token.
            # [[0, 0, 1], [0, 1, 2]] -> [[1], [2]] -> [[2], [3]]
            position_ids = position_ids[:, -1:] + 1

    # Keep every character, including spaces, for exact comparison with
    # the teacher. If we ran out of room, the last ID is still part of the move.
    answers = []
    for ids in written:
        stopped = bool(ids) and ids[-1] == eos
        body = ids[:-1] if stopped else ids
        text = tokenizer.decode(body, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        answers.append(Answer(text, stopped))
    return answers
