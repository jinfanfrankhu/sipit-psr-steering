"""Aligned prompt encoding: identical response token ids under every system prompt."""
import os
from dataclasses import dataclass

import numpy as np
import torch
from ase.data.persona_vectors import load_instructions_for_trait, to_trait_instruction_message
from ase.tokenization_utils import (
    compute_last_input_token_index,
    compute_last_system_token_index,
    create_prompt_and_answer,
)

DATE_STRING = "20 Oct 2025"
# Override only for pipeline smoke tests (e.g. an ungated mirror); real runs use the meta repo.
MODEL_NAME = os.environ.get("TOKEN_ID_MODEL", "meta-llama/Llama-3.2-3B-Instruct")


@dataclass(frozen=True)
class Encoded:
    ids: torch.Tensor  # LongTensor [T]
    sys_end: int  # index of the last system-block token
    input_end: int  # index of the last prompt token (end of assistant header)
    resp_start: int  # first response token
    resp_end: int  # exclusive; trailing special tokens excluded

    @property
    def resp_ids(self) -> torch.Tensor:
        return self.ids[self.resp_start:self.resp_end]


def encode(tok, question: str, answer: str, instruction: str) -> Encoded:
    """instruction="" means unsteered (empty system message, as in the paper code)."""
    text = create_prompt_and_answer(tok, question, answer, system_prompt=instruction,
                                    date_string=DATE_STRING, tokenize=False)
    ids = torch.tensor(tok(text, add_special_tokens=False)["input_ids"], dtype=torch.long)
    if int((ids == tok.bos_token_id).sum()) != 1 or int(ids[0]) != tok.bos_token_id:
        raise ValueError("expected exactly one BOS at position 0")
    sys_end = compute_last_system_token_index(instruction, tok, date_string=DATE_STRING)
    input_end = compute_last_input_token_index(question, instruction, tok, date_string=DATE_STRING)
    prompt_ids = tok.apply_chat_template(
        [{"role": "system", "content": instruction}, {"role": "user", "content": question}],
        add_generation_prompt=True, tokenize=True, date_string=DATE_STRING)
    if ids[:input_end + 1].tolist() != list(prompt_ids):
        raise ValueError("prompt+answer tokenization does not extend the prompt tokenization")
    special = set(tok.all_special_ids)
    resp_end = len(ids)
    while resp_end > input_end + 1 and int(ids[resp_end - 1]) in special:
        resp_end -= 1
    if resp_end <= input_end + 1:
        raise ValueError("answer yields no response tokens")
    return Encoded(ids=ids, sys_end=sys_end, input_end=input_end, resp_start=input_end + 1, resp_end=resp_end)


def trait_messages(trait: str) -> list[str]:
    """The 5 full positive system messages for a trait."""
    pos, _ = load_instructions_for_trait(trait)
    return [to_trait_instruction_message(trait, p) for p in pos]


def negative_messages(trait: str) -> list[str]:
    """The trait's 5 negative instructions, phrased as in the paper's negative examples."""
    _, neg = load_instructions_for_trait(trait)
    return [to_trait_instruction_message("helpful", n) for n in neg]


def sample_positions(resp_len: int, n: int, max_offset: int, seed: int) -> list[int]:
    """Sorted offsets into the response; all eligible offsets if fewer than n."""
    pool = min(resp_len, max_offset)
    if pool <= n:
        return list(range(pool))
    rng = np.random.default_rng(seed)
    return sorted(int(x) for x in rng.choice(pool, size=n, replace=False))
