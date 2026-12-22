"""Phase 0 tests: contracts, GPT-2 loading, greedy baseline, and KV cache probe."""

from __future__ import annotations

import pytest
import torch

from llm_engine.interfaces import (
    BlockManagerBase,
    Request,
    RunnerBase,
    SchedulerBase,
)
from llm_engine.model_loader import greedy_nocache, load_gpt2


@pytest.fixture(scope="module")
def gpt2_bundle():
    return load_gpt2("gpt2")


def test_request_seq_len_and_is_done():
    req_max = Request(req_id=1, prompt_ids=[10, 20, 30], max_new_tokens=3)
    assert req_max.seq_len == 3
    assert req_max.is_done is False

    req_max.output_ids.extend([40, 50])
    assert req_max.seq_len == 5
    assert req_max.is_done is False

    req_max.output_ids.append(60)
    assert req_max.seq_len == 6
    assert req_max.is_done is True

    req_eos = Request(req_id=2, prompt_ids=[10, 20], max_new_tokens=10, eos_id=50256)
    assert req_eos.seq_len == 2
    assert req_eos.is_done is False

    req_eos.output_ids.append(99)
    assert req_eos.seq_len == 3
    assert req_eos.is_done is False

    req_eos.output_ids.append(50256)
    assert req_eos.seq_len == 4
    assert req_eos.is_done is True


def test_abcs_cannot_be_instantiated():
    with pytest.raises(TypeError):
        BlockManagerBase()  # type: ignore[abstract]
    with pytest.raises(TypeError):
        RunnerBase()  # type: ignore[abstract]
    with pytest.raises(TypeError):
        SchedulerBase()  # type: ignore[abstract]


def test_load_gpt2_config(gpt2_bundle):
    model, tok = gpt2_bundle
    assert model.config.n_layer == 12
    assert model.config.n_head == 12
    assert model.config.n_embd == 768
    assert tok is not None


def test_greedy_nocache_returns_five_ints(gpt2_bundle):
    model, tok = gpt2_bundle
    prompt_ids = tok.encode("The capital of France is")
    out_ids = greedy_nocache(model, prompt_ids, 5)
    assert isinstance(out_ids, list)
    assert len(out_ids) == 5
    assert all(isinstance(x, int) for x in out_ids)


@torch.no_grad()
def test_past_key_values_format_probe(gpt2_bundle):
    model, tok = gpt2_bundle
    prompt_ids = tok.encode("The capital of France is")
    prompt_len = len(prompt_ids)
    input_tensor = torch.tensor([prompt_ids], dtype=torch.long)

    out = model(input_ids=input_tensor, use_cache=True)
    pkv = out.past_key_values

    assert isinstance(pkv, tuple), f"Expected tuple past_key_values, got {type(pkv)}"
    assert len(pkv) == 12
    for layer_kv in pkv:
        assert isinstance(layer_kv, tuple)
        assert len(layer_kv) == 2
        k, v = layer_kv
        assert isinstance(k, torch.Tensor)
        assert isinstance(v, torch.Tensor)
        assert k.shape == (1, 12, prompt_len, 64)
        assert v.shape == (1, 12, prompt_len, 64)
