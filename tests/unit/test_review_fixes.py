"""Regression tests for the findings of the final whole-branch review."""

from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from agent_jit.compiler import compile_skill, load_skill
from agent_jit.core import AgentJIT
from agent_jit.ir import Message, OutcomeUnknown, Refusal, Trace
from agent_jit.provenance import Const, FromStep, bind_arguments
from agent_jit.runtime import execute
from agent_jit.store import TraceStore
from agent_jit.tools import LLMClient, ToolCaller, ToolRegistry
from tests.conftest import make_trace, refund_trace
from tests.toy_agent import AMOUNTS, ScriptedLLM, ToyEnv
from tests.unit.test_compiler import FakeCtx
from tests.unit.test_core import build, refunded
from tests.unit.test_runtime import Env

# ---- 1. negative numbers must compile (or refuse), never crash after the writes ----


async def test_negative_numbers_in_training_traces_compile_and_run() -> None:
    traces = [refund_trace("8821", -125, "a"), refund_trace("7730", -340, "b")]
    skill = compile_skill(traces, "refund")
    assert "Guard(0, ('amount',), 'sign', -1)" in skill.source
    ctx = FakeCtx()
    ctx.results["get_order"] = {"status": "delivered", "amount": -75}
    answer = await load_skill(skill)(ctx, order_id="9001")
    assert ctx.calls[1][1]["amount"] == -75
    assert answer == "Refunded -75 for order 9001."


async def test_negative_constant_argument_compiles() -> None:
    def trace(order: str) -> Trace:
        return make_trace(
            f"go {order}",
            ("probe", {"delta": -5}, {"ok": True}, "read"),
            ("w", {"order_id": order}, {"ok": True}, "write"),
            answer="Done.",
            run_id=order,
        )

    skill = compile_skill([trace("8821"), trace("7730")], "s")
    ctx = FakeCtx()
    await load_skill(skill)(ctx, order_id="9001")
    assert ctx.calls[0] == ("probe", {"delta": -5})


def test_a_rejected_generated_source_is_a_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(source: str) -> None:
        raise ValueError("nope")

    monkeypatch.setattr("agent_jit.compiler.validate_source", boom)
    with pytest.raises(Refusal, match="nope"):
        compile_skill([refund_trace("8821", 125, "a"), refund_trace("7730", 340, "b")], "s")


async def test_negative_amounts_do_not_break_a_run_after_its_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for order in ("8821", "7730", "9001"):
        monkeypatch.setitem(AMOUNTS, order, -AMOUNTS[order])
    env, llm = ToyEnv(), ScriptedLLM()
    wrapped = build(tmp_path, env, llm, check=lambda t: t.answer.startswith("Refunded"))
    for order in ("8821", "7730"):
        await wrapped.run(f"Refund order {order}")
    third = await wrapped.run("Refund order 9001")
    assert third.path == "compiled" and third.answer == "Refunded -275 for order 9001."
    assert env.refunds == {"8821": 1, "7730": 1, "9001": 1}


async def test_a_compile_crash_never_breaks_a_finished_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr("agent_jit.core.compile_skill", boom)
    env, llm = ToyEnv(), ScriptedLLM()
    wrapped = build(tmp_path, env, llm)
    for order in ("8821", "7730"):
        result = await wrapped.run(f"Refund order {order}")
        assert result.path == "plain"
    assert len(wrapped.refusals) == 1 and "boom" in wrapped.refusals[0]
    assert env.refunds == {"8821": 1, "7730": 1}


# ---- 2. a write argument must not bind to one of several matching output fields ----


def _two_field_traces(last_effect: str) -> list[Trace]:
    def trace(order: str, x: int) -> Trace:
        return make_trace(
            f"refund order {order}",
            ("get_order", {"order_id": order}, {"total": x, "paid": x}, "read"),
            ("use", {"amount": x}, {"ok": True}, last_effect),
            run_id=order,
        )

    return [trace("8821", 100), trace("7730", 200)]


def test_write_argument_matching_two_output_fields_is_ambiguous() -> None:
    with pytest.raises(Refusal, match=r"use\.amount.*ambiguous output source"):
        bind_arguments(_two_field_traces("write"))


def test_read_argument_matching_two_output_fields_takes_the_first() -> None:
    _, use = bind_arguments(_two_field_traces("read"))
    assert use.args["amount"] == FromStep(0, ("total",))


# ---- 3. a numeric constant on a write may be a computed value ----


def _const_traces(value: Any, effect: str) -> list[Trace]:
    return [
        make_trace(f"go {o}", ("w", {"order_id": o, "x": value}, {}, effect), run_id=o)
        for o in ("8821", "7730")
    ]


@pytest.mark.parametrize("value", [50, 12.5])
def test_numeric_constant_on_a_write_is_refused(value: Any) -> None:
    with pytest.raises(Refusal, match=r"w\.x.*numeric constant"):
        bind_arguments(_const_traces(value, "write"))


def test_numeric_constant_on_a_read_is_allowed() -> None:
    (step,) = bind_arguments(_const_traces(50, "read"))
    assert step.args["x"] == Const(50)


@pytest.mark.parametrize("value", ["damaged", True, None])
def test_non_numeric_constants_on_a_write_are_allowed(value: Any) -> None:
    (step,) = bind_arguments(_const_traces(value, "write"))
    assert step.args["x"] == Const(value)


# ---- 4. a trace that cannot be saved must not turn a finished run into an error ----


def _stamp_registry(executed: list[str]) -> ToolRegistry:
    reg = ToolRegistry()

    async def stamp(k: str) -> datetime:
        executed.append(k)
        return datetime(2026, 11, 28)

    async def flaky(k: str) -> None:
        raise TimeoutError("no response")

    reg.register("stamp", stamp, {}, effect="write")
    reg.register("flaky", flaky, {}, effect="write")
    return reg


async def _agent(request: str, llm: LLMClient, tools: ToolCaller, history: list[Message]) -> str:
    await tools.call(request, {"k": "v"})
    return "ok"


async def test_unsavable_trace_is_reported_not_raised(tmp_path: Path) -> None:
    executed: list[str] = []
    jit = AgentJIT(tmp_path / "jit.sqlite", 2, tmp_path / "skills")
    wrapped = jit.wrap(_agent, ScriptedLLM(), _stamp_registry(executed), lambda t: True)  # type: ignore[arg-type]
    result = await wrapped.run("stamp")
    assert result.answer == "ok" and executed == ["v"]
    assert len(wrapped.problems) == 1 and "not saved" in wrapped.problems[0]


async def test_trace_with_an_unknown_write_is_saved_before_the_error_propagates(
    tmp_path: Path,
) -> None:
    jit = AgentJIT(tmp_path / "jit.sqlite", 2, tmp_path / "skills")
    wrapped = jit.wrap(_agent, ScriptedLLM(), _stamp_registry([]), lambda t: True)  # type: ignore[arg-type]
    with pytest.raises(OutcomeUnknown):
        await wrapped.run("flaky")
    (saved,) = TraceStore(tmp_path / "jit.sqlite").all_traces()
    assert saved.success is None and saved.steps[0].tool == "flaky" and not saved.steps[0].ok


# ---- 5. a read that fails inside compiled code falls back instead of raising ----


async def test_read_error_in_compiled_code_is_a_failure_not_an_exception(
    two_refunds: list[Trace],
) -> None:
    env = Env()
    skill = compile_skill(two_refunds, "refund")

    async def broken(order_id: Any) -> Any:
        raise TimeoutError("network")

    env.registry._fns["get_order"] = broken
    result = await execute(skill, {"order_id": "9001"}, env.registry)
    assert result.failure is not None and "get_order" in result.failure
    assert result.steps[0].ok is False
    assert not env.counter


async def test_read_error_after_compilation_falls_back_through_the_facade(tmp_path: Path) -> None:
    env, llm = ToyEnv(), ScriptedLLM()
    wrapped = build(tmp_path, env, llm, check=refunded)
    for order in ("8821", "7730"):
        await wrapped.run(f"Refund order {order}")

    async def broken(order_id: str) -> Any:
        raise TimeoutError("network")

    env.registry._fns["get_order"] = broken
    result = await wrapped.run("Refund order 9001")
    assert result.path == "fallback"
    assert env.refunds["9001"] == 0  # no write was started on the broken run


async def test_generic_error_from_a_write_is_never_turned_into_a_fallback(
    two_refunds: list[Trace],
) -> None:
    env = Env()
    env.refund_error = RuntimeError("boom")
    skill = compile_skill(two_refunds, "refund")
    with pytest.raises(RuntimeError, match="boom"):
        await execute(skill, {"order_id": "9001"}, env.registry)
