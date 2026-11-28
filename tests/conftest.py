from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest

from agent_jit.ir import Effect, Message, Reply, ToolRejected, Trace, TraceStep
from agent_jit.tools import ToolRegistry, ToolSpec

StepSpec = tuple[Any, ...]


def make_trace(
    request: str,
    *steps: StepSpec,
    answer: str = "done",
    success: bool | None = True,
    run_id: str = "r",
    tokens: int = 0,
) -> Trace:
    """Build a trace. A step is (tool, args, result[, effect[, ok]]); effect defaults to write."""
    built: list[TraceStep] = []
    for i, spec in enumerate(steps):
        tool, args, result = spec[0], spec[1], spec[2]
        effect: Effect = spec[3] if len(spec) > 3 else "write"
        ok: bool = spec[4] if len(spec) > 4 else True
        built.append(TraceStep(i, tool, args, result, effect, ok))
    return Trace(run_id, request, tuple(built), answer, tokens, success)


class FixedTokenLLM:
    """Returns an empty reply that costs 10 tokens."""

    async def complete(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> Reply:
        return Reply("ok", tokens=10)


@pytest.fixture
def llm() -> FixedTokenLLM:
    return FixedTokenLLM()


@pytest.fixture
def registry() -> ToolRegistry:
    reg = ToolRegistry()

    async def get_order(order_id: str) -> dict[str, Any]:
        return {"status": "delivered", "amount": 125}

    async def refuse(**_: Any) -> Any:
        raise ToolRejected("not allowed")

    async def make_object(**_: Any) -> Any:
        return object()

    reg.register("get_order", get_order, {}, effect="read")
    reg.register("refuse", refuse, {})
    reg.register("make_object", make_object, {}, effect="read")
    return reg


@pytest.fixture
def trace() -> Trace:
    return make_trace(
        "refund order 8821",
        ("get_order", {"order_id": "8821"}, {"status": "delivered", "amount": 125}, "read"),
        answer="Refunded.",
        run_id="a",
        tokens=40,
    )


@pytest.fixture
def trace_with_object_result() -> Trace:
    return make_trace("x", ("t", {}, object(), "read"))
