"""The generic tool-loop agent."""

import json
from collections.abc import Mapping, Sequence
from typing import Any

import pytest

from agent_jit.adapters.loop_agent import tool_loop_agent
from agent_jit.ir import Message, Reply, ToolCallReq, ToolRejected
from agent_jit.tools import ToolRegistry, ToolSpec
from tests.toy_agent import ScriptedLLM, ToyEnv


async def test_loop_agent_completes_refund_with_scripted_llm() -> None:
    env = ToyEnv()
    answer = await tool_loop_agent("Refund order 8821", ScriptedLLM(), env.registry, [])
    assert answer == "Refunded 125 for order 8821."
    assert env.refunds["8821"] == 1


class CallsOnceThenStops:
    def __init__(self) -> None:
        self.seen: list[Message] = []

    async def complete(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> Reply:
        if messages[-1].role == "user":
            return Reply("", (ToolCallReq("c1", "locked", {}),), tokens=1)
        self.seen.append(messages[-1])
        return Reply("done", tokens=1)


async def test_loop_agent_feeds_rejections_back_as_error_results() -> None:
    registry = ToolRegistry()

    async def locked() -> Mapping[str, Any]:
        raise ToolRejected("nope")

    registry.register("locked", locked, {}, effect="read")
    llm = CallsOnceThenStops()
    assert await tool_loop_agent("go", llm, registry, []) == "done"
    assert json.loads(llm.seen[0].content) == {"error": "nope"}
    assert llm.seen[0].tool_call_id == "c1"


class AlwaysCalls:
    async def complete(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> Reply:
        return Reply("", (ToolCallReq(f"c{len(messages)}", "ping", {}),), tokens=1)


async def test_loop_agent_raises_when_turn_cap_is_hit() -> None:
    registry = ToolRegistry()

    async def ping() -> Mapping[str, Any]:
        return {"ok": True}

    registry.register("ping", ping, {}, effect="read")
    with pytest.raises(RuntimeError, match="did not finish"):
        await tool_loop_agent("go", AlwaysCalls(), registry, [], max_turns=3)


class CallsGhost:
    def __init__(self) -> None:
        self.seen: list[Message] = []

    async def complete(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> Reply:
        if messages[-1].role == "user":
            return Reply("", (ToolCallReq("g1", "ghost", {}),), tokens=1)
        self.seen.append(messages[-1])
        return Reply("recovered", tokens=1)


async def test_loop_agent_feeds_an_unknown_tool_back_as_an_error_result() -> None:
    llm = CallsGhost()
    assert await tool_loop_agent("go", llm, ToolRegistry(), []) == "recovered"
    assert "unknown tool" in json.loads(llm.seen[0].content)["error"]
