"""Phase 1 tests: SimpleRunner correctness, interleaving isolation, errors, and cleanup."""

from __future__ import annotations

from typing import List

import pytest
import torch

from llm_engine.model_loader import greedy_nocache, load_gpt2
from llm_engine.simple_runner import SimpleRunner

PROMPTS: List[str] = [
    "Hello world today",
    "The capital of France is",
    "In computer science, caching helps reduce latency by",
    "Once upon a time in a quiet village near the mountains, a young clockmaker",
    "Transformers rely on self-attention mechanisms to model dependencies across tokens in a sequence.",
    "To make a good cup of coffee, start with freshly ground beans and hot water.",
    "The solar system consists of the Sun and the celestial objects bound to it by gravity.",
    "A well-tested software library separates clear interfaces from implementation details so modules evolve safely.",
    "During winter nights, telescopes capture faint light from distant galaxies far beyond our Milky Way.",
    (
        "When designing an inference engine for autoregressive language models, "
        "storing past keys and values avoids recomputing earlier tokens at every "
        "decoding step and dramatically improves throughput on long sequences."
    ),
]


@pytest.fixture(scope="module")
def gpt2_bundle():
    return load_gpt2("gpt2")


@torch.no_grad()
def _nocache_top1_top2_gap(model, prefix_ids: List[int]) -> float:
    device = next(model.parameters()).device
    ids = torch.tensor([list(prefix_ids)], dtype=torch.long, device=device)
    out = model(input_ids=ids, use_cache=False)
    top2 = torch.topk(out.logits[0, -1], k=2).values
    return float((top2[0] - top2[1]).item())


def test_matches_greedy_nocache_ten_prompts(gpt2_bundle):
    model, tok = gpt2_bundle
    runner = SimpleRunner(model)
    n_new = 24
    exact_matches = 0
    near_tie_mismatches = []

    for idx, text in enumerate(PROMPTS):
        prompt_ids = tok.encode(text)
        assert 3 <= len(prompt_ids) <= 40, (
            f"Prompt {idx} length {len(prompt_ids)} outside [3, 40]"
        )

        ref = greedy_nocache(model, prompt_ids, n_new)
        got = runner.generate(idx, prompt_ids, n_new)
        assert len(got) == n_new

        if got == ref:
            exact_matches += 1
        else:
            mismatch_pos = next(
                pos for pos, (a, b) in enumerate(zip(got, ref)) if a != b
            )
            prefix = prompt_ids + ref[:mismatch_pos]
            gap = _nocache_top1_top2_gap(model, prefix)
            assert gap < 1e-3, (
                f"Prompt {idx} mismatched at pos {mismatch_pos}: "
                f"got={got[mismatch_pos]}, ref={ref[mismatch_pos]}, "
                f"top1-top2 gap={gap:.6g} (>= 1e-3)"
            )
            near_tie_mismatches.append((idx, mismatch_pos, gap))

    print(f"Exact matches: {exact_matches}/{len(PROMPTS)}")
    if near_tie_mismatches:
        print(f"Near-tie mismatches (gap < 1e-3): {near_tie_mismatches}")


def test_interleaved_requests_no_state_leakage(gpt2_bundle):
    model, tok = gpt2_bundle
    runner = SimpleRunner(model)
    n_new = 16

    prompt_a = tok.encode("The quick brown fox jumps over the")
    prompt_b = tok.encode("Artificial intelligence research focuses on building systems that")

    alone_a = runner.generate(100, prompt_a, n_new)
    alone_b = runner.generate(101, prompt_b, n_new)

    tok_a = runner.prefill(1, prompt_a)
    tok_b = runner.prefill(2, prompt_b)
    inter_a = [tok_a]
    inter_b = [tok_b]

    for _ in range(n_new - 1):
        tok_a = runner.decode(1, tok_a)
        tok_b = runner.decode(2, tok_b)
        inter_a.append(tok_a)
        inter_b.append(tok_b)

    runner.release(1)
    runner.release(2)

    assert inter_a == alone_a
    assert inter_b == alone_b
    assert len(runner._past) == 0


def test_error_handling(gpt2_bundle):
    model, tok = gpt2_bundle
    runner = SimpleRunner(model)
    prompt = tok.encode("Hello world today")

    with pytest.raises(ValueError):
        runner.prefill(1, [])

    runner.prefill(1, prompt)
    try:
        with pytest.raises(ValueError):
            runner.prefill(1, prompt)
        with pytest.raises(ValueError):
            runner.decode(999, 42)
        with pytest.raises(ValueError):
            runner.release(999)
    finally:
        runner.release(1)


def test_release_empties_internal_dict(gpt2_bundle):
    model, tok = gpt2_bundle
    runner = SimpleRunner(model)
    prompt = tok.encode("Testing cache cleanup after release")

    runner.prefill(7, prompt)
    assert 7 in runner._past

    runner.release(7)
    assert runner._past == {}
    assert len(runner._past) == 0
