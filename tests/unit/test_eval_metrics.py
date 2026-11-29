"""Episode metrics: net tokens (compile cost included), rates and percentiles."""

import pytest

from agent_jit.eval.metrics import EpisodeResult, cumulative_net_tokens, summarize


def ep(
    tokens: int = 0,
    compile_tokens: int = 0,
    seconds: float = 1.0,
    path: str = "agent",
    success: bool = True,
) -> EpisodeResult:
    return EpisodeResult("r", "a", tokens, compile_tokens, seconds, path, success)


def test_cumulative_net_tokens_counts_compile_tokens_once() -> None:
    results = [ep(100), ep(100, compile_tokens=40), ep(0, path="compiled"), ep(20)]
    assert cumulative_net_tokens(results) == [100, 240, 240, 260]


def test_summarize_rates_and_totals() -> None:
    results = [
        ep(100, seconds=1.0),
        ep(100, 50, seconds=2.0, success=False),
        ep(10, seconds=3.0, path="compiled"),
        ep(0, seconds=4.0, path="cache"),
        ep(90, seconds=5.0, path="fallback"),
    ]
    s = summarize(results)
    assert s["episodes"] == 5
    assert s["success_rate"] == pytest.approx(0.8)
    assert s["hit_rate"] == pytest.approx(0.4)
    assert s["fallback_rate"] == pytest.approx(0.2)
    assert s["net_tokens"] == 350
    assert s["p50_seconds"] == 3.0
    assert s["p95_seconds"] == 5.0


def test_summarize_empty_returns_zeros() -> None:
    s = summarize([])
    assert s["episodes"] == 0
    assert s["net_tokens"] == 0
    assert s["success_rate"] == 0.0
    assert s["p95_seconds"] == 0.0


def test_replay_counts_as_a_hit() -> None:
    assert summarize([ep(path="replay")])["hit_rate"] == 1.0
