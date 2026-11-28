"""Recording wrappers around an LLM client and a tool caller."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import Any

from agent_jit.ir import Message, Reply, ToolRejected, TraceStep
from agent_jit.tools import LLMClient, ToolCaller, ToolSpec


class RecordingLLM:
    def __init__(self, inner: LLMClient) -> None:
        self._inner = inner
        self.tokens = 0
        self.calls = 0

    async def complete(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> Reply:
        reply = await self._inner.complete(messages, tools)
        self.calls += 1
        self.tokens += reply.tokens
        return reply


class RecordingTools:
    def __init__(self, inner: ToolCaller) -> None:
        self._inner = inner
        self._steps: list[TraceStep] = []

    @property
    def steps(self) -> tuple[TraceStep, ...]:
        return tuple(self._steps)

    def specs(self) -> tuple[ToolSpec, ...]:
        return self._inner.specs()

    def spec(self, name: str) -> ToolSpec:
        return self._inner.spec(name)

    async def call(self, name: str, args: Mapping[str, Any]) -> Any:
        effect = self._inner.spec(name).effect
        index = len(self._steps)
        frozen_args = copy.deepcopy(dict(args))
        try:
            result = await self._inner.call(name, args)
        except ToolRejected as exc:
            failed = TraceStep(index, name, frozen_args, {"error": str(exc)}, effect, False)
            self._steps.append(failed)
            raise
        except BaseException as exc:
            self._steps.append(
                TraceStep(index, name, frozen_args, {"error": type(exc).__name__}, effect, False)
            )
            raise
        self._steps.append(TraceStep(index, name, frozen_args, copy.deepcopy(result), effect, True))
        return result
