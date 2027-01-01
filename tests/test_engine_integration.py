"""Real-model integration tests.

Skipped unless FORGE_RUN_MODEL_TESTS=1, because they download distilgpt2
(~340 MB) on first run. Run with:

    FORGE_RUN_MODEL_TESTS=1 python -m pytest tests/test_engine_integration.py -v
"""
import os

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("FORGE_RUN_MODEL_TESTS") != "1",
    reason="set FORGE_RUN_MODEL_TESTS=1 to run real-model tests",
)

from forge.engine import GenerationConfig, InferenceEngine  # noqa: E402

PROMPT = "Artificial intelligence will change the world by"


@pytest.fixture(scope="module")
def fp32_engine():
    engine = InferenceEngine("distilgpt2", precision="fp32").load()
    yield engine
    engine.unload()


def test_greedy_generation_is_deterministic(fp32_engine):
    cfg = GenerationConfig(prompt=PROMPT, max_new_tokens=16, temperature=0.0)
    first = fp32_engine.generate(cfg)
    second = fp32_engine.generate(cfg)
    assert first.text == second.text
    assert first.generated_tokens == 16
    assert first.ttft_ms > 0 and first.decode_tokens_per_sec > 0


def test_kv_cache_does_not_change_greedy_output(fp32_engine):
    cached = fp32_engine.generate(GenerationConfig(
        prompt=PROMPT, max_new_tokens=16, temperature=0.0, use_cache=True))
    uncached = fp32_engine.generate(GenerationConfig(
        prompt=PROMPT, max_new_tokens=16, temperature=0.0, use_cache=False))
    # The cache is a pure optimisation: same maths, same tokens.
    assert cached.text == uncached.text


def test_batch_matches_single_greedy(fp32_engine):
    single = fp32_engine.generate(GenerationConfig(
        prompt=PROMPT, max_new_tokens=12, temperature=0.0))
    batch = fp32_engine.generate_batch([PROMPT, PROMPT], max_new_tokens=12)
    assert batch.texts[0] == single.text
    assert batch.aggregate_tokens_per_sec > batch.per_sequence_tokens_per_sec


def test_int8_is_smaller_and_quantizes_layers():
    engine = InferenceEngine("distilgpt2", precision="int8").load()
    try:
        info = engine.info()
        assert info["quantized_linear_layers"] > 0
        assert info["weight_mb"] < 318.5  # fp32 weight size
        result = engine.generate(GenerationConfig(
            prompt=PROMPT, max_new_tokens=8, temperature=0.0))
        assert result.generated_tokens == 8
    finally:
        engine.unload()
