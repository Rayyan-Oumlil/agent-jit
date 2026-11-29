"""Baselines the JIT is compared against.

Each baseline runs a request and returns ``(answer, llm_tokens, path)``. They cannot tell a
correct run from a wrong one; the harness scores every episode with the environment's own check,
so a cache hit that skips a task's writes fails that check.

* ``PlainBaseline``: the agent with no caching.
* ``ExactMatchCache``: answers an identical request from the stored answer, running no tools.
* ``SemanticCache``: same, for near-duplicate requests. The similarity is lexical (Jaccard over
  lowercase words), a stand-in for an embedding model, not a measurement of one.
* ``LoopReplay``: for a similar request, replays the first run's tool calls verbatim, with the
  old arguments and no LLM call (a one-shot replay in the spirit of LOOP, not a reimplementation).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any, Protocol

from agent_jit.ir import Message
from agent_jit.tools import Agent, LLMClient, ToolCaller
from agent_jit.tracer import RecordingLLM, RecordingTools


class Baseline(Protocol):
    async def run(self, request: str, tools: ToolCaller) -> tuple[str, int, str]: ...


def _words(text: str) -> frozenset[str]:
    return frozenset(re.findall(r"\w+", text.lower()))


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    return len(a & b) / len(a | b) if a | b else 1.0


class PlainBaseline:
    def __init__(self, agent: Agent, llm: LLMClient) -> None:
        self._agent = agent
        self._llm = RecordingLLM(llm)

    async def run(self, request: str, tools: ToolCaller) -> tuple[str, int, str]:
        before = self._llm.tokens
        answer = await self._agent(request, self._llm, tools, [Message("user", request)])
        return answer, self._llm.tokens - before, "agent"


class ExactMatchCache:
    def __init__(self, inner: Baseline) -> None:
        self._inner = inner
        self._answers: dict[str, str] = {}

    async def run(self, request: str, tools: ToolCaller) -> tuple[str, int, str]:
        if request in self._answers:
            return self._answers[request], 0, "cache"
        answer, tokens, path = await self._inner.run(request, tools)
        self._answers[request] = answer
        return answer, tokens, path


class SemanticCache:
    def __init__(self, inner: Baseline, threshold: float = 0.8) -> None:
        self._inner = inner
        self._threshold = threshold
        self._entries: list[tuple[frozenset[str], str]] = []

    async def run(self, request: str, tools: ToolCaller) -> tuple[str, int, str]:
        words = _words(request)
        best = max(self._entries, key=lambda e: _jaccard(words, e[0]), default=None)
        if best is not None and _jaccard(words, best[0]) >= self._threshold:
            return best[1], 0, "cache"
        answer, tokens, path = await self._inner.run(request, tools)
        self._entries.append((words, answer))
        return answer, tokens, path


class LoopReplay:
    def __init__(self, inner: Baseline, threshold: float = 0.8) -> None:
        self._inner = inner
        self._threshold = threshold
        self._runs: list[tuple[frozenset[str], list[tuple[str, Mapping[str, Any]]], str]] = []

    async def run(self, request: str, tools: ToolCaller) -> tuple[str, int, str]:
        words = _words(request)
        best = max(self._runs, key=lambda r: _jaccard(words, r[0]), default=None)
        if best is not None and _jaccard(words, best[0]) >= self._threshold:
            for name, args in best[1]:
                await tools.call(name, args)
            return best[2], 0, "replay"
        recording = RecordingTools(tools)
        answer, tokens, path = await self._inner.run(request, recording)
        calls = [(s.tool, s.args) for s in recording.steps if s.ok]
        self._runs.append((words, calls, answer))
        return answer, tokens, path
