"""Phase 1: Simple unbatched KV-cache runner using Hugging Face past_key_values."""

from __future__ import annotations

from typing import Dict, List

import torch
from transformers import GPT2LMHeadModel

from llm_engine.interfaces import RunnerBase


class SimpleRunner(RunnerBase):
    """Unbatched runner that caches HF ``past_key_values`` per request ID."""

    def __init__(self, model: GPT2LMHeadModel) -> None:
        self.model = model
        self._past: Dict[int, tuple] = {}

    def _device(self) -> torch.device:
        return next(self.model.parameters()).device

    def prefill(self, req_id: int, prompt_ids: List[int]) -> int:
        if req_id in self._past:
            raise ValueError(f"req_id {req_id} already has active KV cache")
        if not prompt_ids:
            raise ValueError("prompt_ids must not be empty")

        input_ids = torch.tensor([list(prompt_ids)], dtype=torch.long, device=self._device())
        with torch.no_grad():
            out = self.model(input_ids=input_ids, use_cache=True)
        self._past[req_id] = out.past_key_values
        return int(out.logits[0, -1].argmax(dim=-1).item())

    def decode(self, req_id: int, last_token: int) -> int:
        if req_id not in self._past:
            raise ValueError(f"Unknown req_id {req_id}")

        stored = self._past[req_id]
        input_ids = torch.tensor([[last_token]], dtype=torch.long, device=self._device())
        with torch.no_grad():
            out = self.model(
                input_ids=input_ids,
                past_key_values=stored,
                use_cache=True,
            )
        self._past[req_id] = out.past_key_values
        return int(out.logits[0, -1].argmax(dim=-1).item())

    def release(self, req_id: int) -> None:
        if req_id not in self._past:
            raise ValueError(f"Unknown req_id {req_id}")
        del self._past[req_id]

    def generate(self, req_id: int, prompt_ids: List[int], n_new: int) -> List[int]:
        if n_new < 0:
            raise ValueError(f"n_new must be non-negative, got {n_new}")
        if n_new == 0:
            return []

        token = self.prefill(req_id, prompt_ids)
        tokens: List[int] = [token]
        try:
            for _ in range(n_new - 1):
                token = self.decode(req_id, token)
                tokens.append(token)
        finally:
            self.release(req_id)
        return tokens
