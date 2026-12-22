"""Model loading and uncached greedy generation baseline for GPT-2."""

from __future__ import annotations

from typing import List, Tuple

import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast


def load_gpt2(name: str = "gpt2") -> Tuple[GPT2LMHeadModel, GPT2TokenizerFast]:
    """Load GPT-2 model (float32, eval mode) and fast tokenizer."""
    torch.manual_seed(0)
    tokenizer = GPT2TokenizerFast.from_pretrained(name)
    model = GPT2LMHeadModel.from_pretrained(name, torch_dtype=torch.float32)
    model.eval()
    return model, tokenizer


@torch.no_grad()
def greedy_nocache(model: GPT2LMHeadModel, prompt_ids: List[int], n_new: int) -> List[int]:
    """Generate ``n_new`` tokens greedily without KV caching."""
    device = next(model.parameters()).device
    ids = torch.tensor([list(prompt_ids)], dtype=torch.long, device=device)
    generated: List[int] = []
    for _ in range(n_new):
        out = model(input_ids=ids, use_cache=False)
        next_token = int(out.logits[0, -1, :].argmax(dim=-1).item())
        generated.append(next_token)
        next_tensor = torch.tensor([[next_token]], dtype=torch.long, device=device)
        ids = torch.cat([ids, next_tensor], dim=1)
    return generated
