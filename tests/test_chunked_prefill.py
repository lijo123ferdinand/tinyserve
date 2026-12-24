"""Chunked prefill changes when tokens are computed, never what comes out."""
import pytest

from tinyserve.engine import EngineConfig, LLMEngine
from tinyserve.sampling import SamplingParams

SYSTEM = "You are a helpful Shakespearean assistant. Answer in verse.\n" * 2
PROMPTS = ["ROMEO:", SYSTEM + "Who art thou?", "To be, or not", SYSTEM + "What news?",
           "KING RICHARD III:\nNow is the winter of our discontent", SYSTEM + "Speak!"]
SAMPLED = SamplingParams(max_tokens=40, temperature=0.8, repetition_penalty=1.2, seed=11)


def engine(model, tok, **kw):
    cfg = dict(num_blocks=128, block_size=8, max_num_seqs=8, max_num_batched_tokens=256)
    cfg.update(kw)
    return LLMEngine(model, tok, EngineConfig(**cfg))


def chunked(model, tok, **kw):
    cfg = dict(enable_chunked_prefill=True, max_num_batched_tokens=16)
    cfg.update(kw)
    return engine(model, tok, **cfg)


def run(eng, prompts, params):
    """Like generate(), but also record the number of tokens in every step."""
    sizes, forward = [], eng.model.forward

    def counting(tokens, *args):
        sizes.append(len(tokens))
        return forward(tokens, *args)

    eng.model.forward = counting
    try:
        outs = eng.generate(prompts, params)
    finally:
        del eng.model.forward
    return [[c.token_ids for c in o] for o in outs], sizes


@pytest.mark.parametrize("cache", [True, False])
@pytest.mark.parametrize("budget", [8, 16, 33])
def test_outputs_identical_and_budget_respected(model, tok, cache, budget):
    want, _ = run(engine(model, tok, enable_prefix_caching=cache), PROMPTS, SAMPLED)
    eng = chunked(model, tok, enable_prefix_caching=cache, max_num_batched_tokens=budget)
    got, sizes = run(eng, PROMPTS, SAMPLED)
    assert got == want
    assert max(sizes) <= budget
    assert eng.bm.alloc.num_used == 0


def test_with_prefix_cache_hits_and_stats(model, tok):
    prompts = PROMPTS[1::2]          # the three that share SYSTEM
    off = engine(model, tok, enable_prefix_caching=False)
    on = chunked(model, tok, max_num_seqs=1, max_num_batched_tokens=10)   # serial => hits
    assert run(on, prompts, SAMPLED)[0] == run(off, prompts, SAMPLED)[0]
    assert on.stats.cached_prompt_tokens >= 2 * (len(SYSTEM) // 8) * 8
    assert on.stats.prefill_tokens + on.stats.cached_prompt_tokens == sum(map(len, prompts))


def test_under_preemption(model, tok):
    want, _ = run(engine(model, tok), PROMPTS, SAMPLED)
    eng = chunked(model, tok, num_blocks=44, block_size=4, max_model_len=176)
    got, sizes = run(eng, PROMPTS, SAMPLED)
    assert eng.scheduler.num_preemptions > 0 and max(sizes) <= 16
    assert got == want and eng.bm.alloc.num_used == 0


def test_with_parallel_sampling(model, tok):
    p = SamplingParams(n=3, max_tokens=20, temperature=1.0, seed=5)
    want, _ = run(engine(model, tok), PROMPTS[:4], p)
    got, sizes = run(chunked(model, tok), PROMPTS[:4], p)
    assert got == want and max(sizes) <= 16


def test_running_decodes_get_a_token_every_step(model, tok):
    eng = chunked(model, tok, max_num_batched_tokens=16)
    short = eng.add_request("ROMEO:", SamplingParams(max_tokens=60, temperature=0))
    eng.step()
    eng.add_request(SYSTEM, SamplingParams(max_tokens=2))
    for _ in range(12):
        assert [o.request_id for o in eng.step()].count(short) == 1


def test_abort_and_stats_mid_prefill(model, tok):
    eng = chunked(model, tok)
    rid = eng.add_request(SYSTEM, SamplingParams(max_tokens=4))
    assert eng.step() == [] and eng.has_unfinished()     # no token until prefill ends
    eng.abort(rid)
    assert eng.bm.alloc.num_used == 0 and not eng.has_unfinished()


def test_budget_validation(model, tok):
    with pytest.raises(ValueError):
        engine(model, tok, max_num_batched_tokens=16)            # unchunked: too small
    with pytest.raises(ValueError):
        chunked(model, tok, max_num_batched_tokens=4)            # < max_num_seqs
