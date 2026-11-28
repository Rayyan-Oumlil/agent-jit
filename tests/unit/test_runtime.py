from collections import Counter
from typing import Any

import pytest

from agent_jit.compiler import CompiledSkill, compile_skill
from agent_jit.ir import Message, OutcomeUnknown, ToolRejected, Trace, TraceStep
from agent_jit.runtime import Context, ExecFailure, execute, synthetic_history
from agent_jit.tools import ToolRegistry
from tests.conftest import make_trace


class Env:
    """Tools for the refund skill, with knobs for what get_order and refund_order do."""

    def __init__(self) -> None:
        self.counter: Counter[str] = Counter()
        self.order: dict[str, Any] = {"status": "delivered", "amount": 75}
        self.refund_result: dict[str, Any] = {"status": "refunded"}
        self.refund_error: BaseException | None = None
        self.registry = ToolRegistry()

        async def get_order(order_id: Any) -> dict[str, Any]:
            self.counter["get_order"] += 1
            return self.order

        async def refund_order(order_id: Any, amount: Any) -> dict[str, Any]:
            self.counter["refund_order"] += 1
            if self.refund_error is not None:
                raise self.refund_error
            return self.refund_result

        self.registry.register("get_order", get_order, {}, effect="read")
        self.registry.register("refund_order", refund_order, {}, effect="write")


@pytest.fixture
def env() -> Env:
    return Env()


@pytest.fixture
def skill(two_refunds: list[Trace]) -> CompiledSkill:
    return compile_skill(two_refunds, "refund")


async def test_happy_path_runs_every_step_and_answers(env: Env, skill: CompiledSkill) -> None:
    result = await execute(skill, {"order_id": "9001"}, env.registry)
    assert result.failure is None
    assert result.answer == "Refunded 75 for order 9001."
    assert [s.tool for s in result.steps] == ["get_order", "refund_order"]
    assert [s.effect for s in result.steps] == ["read", "write"]


async def test_guard_failure_stops_before_next_tool(env: Env, skill: CompiledSkill) -> None:
    env.order = {"status": "cancelled", "amount": 75}
    result = await execute(skill, {"order_id": "9001"}, env.registry)
    assert result.failure is not None and "step 0" in result.failure
    assert result.answer is None
    assert env.counter == Counter({"get_order": 1})
    assert [s.tool for s in result.steps] == ["get_order"]


async def test_failed_guard_on_a_write_result_keeps_the_executed_write(
    env: Env, skill: CompiledSkill
) -> None:
    env.refund_result = {"status": "pending_review"}
    result = await execute(skill, {"order_id": "9002"}, env.registry)
    assert result.failure is not None and "step 1" in result.failure
    assert [s.tool for s in result.steps] == ["get_order", "refund_order"]
    assert result.steps[1].result == {"status": "pending_review"}
    assert env.counter["refund_order"] == 1


async def test_rejected_write_is_a_failure_and_appears_with_its_error(
    env: Env, skill: CompiledSkill
) -> None:
    env.refund_error = ToolRejected("order locked")
    result = await execute(skill, {"order_id": "9001"}, env.registry)
    assert result.failure is not None and "order locked" in result.failure
    assert result.steps[1].ok is False
    assert result.steps[1].result == {"error": "order locked"}


async def test_outcome_unknown_propagates_without_fallback(env: Env, skill: CompiledSkill) -> None:
    env.refund_error = OutcomeUnknown("timed out")
    with pytest.raises(OutcomeUnknown):
        await execute(skill, {"order_id": "9001"}, env.registry)


async def test_transform_error_is_a_failure_before_any_tool_runs(env: Env) -> None:
    def trace(order: int, amount: int) -> Trace:
        return make_trace(
            f"Refund order {order}",
            ("get_order", {"order_id": order}, {"status": "delivered", "amount": amount}, "read"),
            (
                "refund_order",
                {"order_id": order, "amount": amount},
                {"status": "refunded"},
                "write",
            ),
            answer=f"Refunded order {order}.",
        )

    skill = compile_skill([trace(8821, 125), trace(7730, 340)], "refund")
    result = await execute(skill, {"order_id": "not-a-number"}, env.registry)
    assert result.failure is not None
    assert result.steps == () and not env.counter


async def test_wrong_parameter_names_fail_loudly(env: Env, skill: CompiledSkill) -> None:
    with pytest.raises(ValueError, match="parameters"):
        await execute(skill, {"wrong": "1"}, env.registry)
    assert not env.counter


async def test_context_get_fails_loudly_on_missing_path_and_bad_transform(env: Env) -> None:
    ctx = Context(env.registry)
    assert ctx.get({"a": [5]}, ("a", 0), "identity") == 5
    with pytest.raises(ExecFailure):
        ctx.get({"a": 1}, ("b",), "identity")
    with pytest.raises(ExecFailure):
        ctx.get("x", (), "to_int")
    with pytest.raises(KeyError):
        ctx.get("x", (), "no_such_transform")


def _steps() -> tuple[TraceStep, ...]:
    return (
        TraceStep(0, "get_order", {"order_id": "9001"}, {"amount": 75}, "read", True),
        TraceStep(1, "refund_order", {"order_id": "9001"}, {"error": "locked"}, "write", False),
    )


def test_history_pairs_every_call_with_a_result() -> None:
    h = synthetic_history("refund 9001", _steps())
    assert [m.role for m in h] == ["user", "assistant", "tool", "assistant", "tool"]
    assert h[0] == Message("user", "refund 9001")
    assert h[2].tool_call_id == h[1].tool_calls[0].id == "jit_0"
    assert h[4].tool_call_id == h[3].tool_calls[0].id == "jit_1"
    assert h[1].tool_calls[0].name == "get_order"
    assert h[1].tool_calls[0].args == {"order_id": "9001"}
    assert h[2].content == '{"amount": 75}'
    assert h[4].content == '{"error": "locked"}'


def test_history_without_steps_is_just_the_request() -> None:
    assert synthetic_history("hi", ()) == (Message("user", "hi"),)


def test_history_tolerates_a_result_that_is_not_json() -> None:
    step = TraceStep(0, "t", {}, object(), "write", True)
    h = synthetic_history("x", (step,))
    assert h[2].role == "tool" and "object" in h[2].content
