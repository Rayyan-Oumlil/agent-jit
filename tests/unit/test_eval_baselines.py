"""Cache baselines: what they save, and where they go stale."""

from collections.abc import Mapping, Sequence
from typing import Any

from agent_jit.adapters.loop_agent import tool_loop_agent
from agent_jit.eval.baselines import ExactMatchCache, LoopReplay, PlainBaseline, SemanticCache
from agent_jit.ir import Message, Reply
from agent_jit.tools import ToolCaller, ToolSpec
from tests.toy_agent import AGENT_TOKENS, ScriptedLLM, ToyEnv


class CountingTools:
    def __init__(self, inner: ToolCaller) -> None:
        self._inner = inner
        self.calls: list[tuple[str, Mapping[str, Any]]] = []

    def specs(self) -> tuple[ToolSpec, ...]:
        return self._inner.specs()

    def spec(self, name: str) -> ToolSpec:
        return self._inner.spec(name)

    async def call(self, name: str, args: Mapping[str, Any]) -> Any:
        self.calls.append((name, dict(args)))
        return await self._inner.call(name, args)


def plain() -> PlainBaseline:
    return PlainBaseline(tool_loop_agent, ScriptedLLM())


async def test_plain_counts_llm_tokens_and_reports_path_agent() -> None:
    env = ToyEnv()
    answer, tokens, path = await plain().run("Refund order 8821", env.registry)
    assert answer == "Refunded 125 for order 8821."
    assert tokens == 3 * AGENT_TOKENS
    assert path == "agent"


async def test_plain_reports_tokens_per_run_not_cumulative() -> None:
    baseline, env = plain(), ToyEnv()
    await baseline.run("Refund order 8821", env.registry)
    _, tokens, _ = await baseline.run("Refund order 7730", env.registry)
    assert tokens == 3 * AGENT_TOKENS


async def test_exact_cache_hits_only_identical_text_and_runs_no_tools() -> None:
    cache, env = ExactMatchCache(plain()), ToyEnv()
    await cache.run("Refund order 8821", env.registry)
    tools = CountingTools(env.registry)
    answer, tokens, path = await cache.run("Refund order 8821", tools)
    assert (answer, tokens, path) == ("Refunded 125 for order 8821.", 0, "cache")
    assert tools.calls == []
    _, _, miss_path = await cache.run("Refund order 7730", env.registry)
    assert miss_path == "agent"


async def test_semantic_cache_hits_near_duplicates_and_misses_below_threshold() -> None:
    cache, env = SemanticCache(plain(), threshold=0.6), ToyEnv()
    await cache.run("please refund order 8821 today", env.registry)
    _, _, near = await cache.run("refund order 8821 today please", env.registry)
    _, _, far = await cache.run("Refund order 9001", env.registry)
    assert near == "cache"
    assert far == "agent"


async def test_semantic_cache_serves_the_stale_answer_for_a_different_order() -> None:
    cache, env = SemanticCache(plain(), threshold=0.5), ToyEnv()
    await cache.run("Refund order 8821 now", env.registry)
    answer, _, path = await cache.run("Refund order 7730 now", env.registry)
    assert path == "cache"
    assert answer == "Refunded 125 for order 8821."
    assert env.refunds["7730"] == 0


async def test_loop_replay_repeats_the_first_runs_calls_verbatim() -> None:
    replay, env = LoopReplay(plain(), threshold=0.5), ToyEnv()
    await replay.run("Refund order 8821 now", env.registry)
    tools = CountingTools(env.registry)
    answer, tokens, path = await replay.run("Refund order 7730 now", tools)
    assert path == "replay"
    assert tokens == 0
    assert [name for name, _ in tools.calls] == ["get_order", "refund_order"]
    assert tools.calls[0][1] == {"order_id": "8821"}  # stale argument, not 7730
    assert answer == "Refunded 125 for order 8821."


class Silent:
    async def complete(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> Reply:
        return Reply("no tools needed", tokens=5)


async def test_loop_replay_with_no_tool_calls_replays_the_answer() -> None:
    replay = LoopReplay(PlainBaseline(tool_loop_agent, Silent()), threshold=0.5)
    env = ToyEnv()
    await replay.run("say hello there", env.registry)
    assert await replay.run("say hello there", env.registry) == ("no tools needed", 0, "replay")
