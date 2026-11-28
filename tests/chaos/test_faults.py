"""Inject faults into tools after a skill is compiled; the safety invariants must still hold."""

import dataclasses
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from typing import Any

import pytest

from agent_jit.core import RunResult
from agent_jit.ir import OutcomeUnknown, ToolRejected
from agent_jit.tools import ToolCaller, ToolSpec
from tests.toy_agent import ScriptedLLM, ToyEnv
from tests.unit.test_core import build

Inner = Callable[[], Awaitable[Any]]
Fault = Callable[[str, Inner], Awaitable[Any]]


class FaultyTools:
    """Wraps a ToolCaller; ``fault`` fires once, on its first matching call."""

    def __init__(self, inner: ToolCaller) -> None:
        self.inner = inner
        self.fault: Fault | None = None
        self.fired = 0

    def specs(self) -> tuple[ToolSpec, ...]:
        return self.inner.specs()

    def spec(self, name: str) -> ToolSpec:
        return self.inner.spec(name)

    async def call(self, name: str, args: Mapping[str, Any]) -> Any:
        async def real() -> Any:
            return await self.inner.call(name, args)

        if self.fault is None or self.fired:
            return await real()
        self.fired += 1
        return await self.fault(name, real)


def on(tool: str, change: Callable[[Any], Any]) -> Fault:
    async def fault(name: str, real: Inner) -> Any:
        result = await real()
        return change(result) if name == tool else result

    return fault


def raising(tool: str, exc: Exception, after: bool) -> Fault:
    async def fault(name: str, real: Inner) -> Any:
        if name != tool:
            return await real()
        if after:
            await real()
        raise exc

    return fault


FAULTS: dict[str, Fault] = {
    "dropped_key": on("get_order", lambda r: {k: v for k, v in r.items() if k != "amount"}),
    "amount_as_string": on("get_order", lambda r: {**r, "amount": str(r["amount"])}),
    "empty_dict": on("get_order", lambda r: {}),
    "read_rejected_429": raising("get_order", ToolRejected("429 too many requests"), after=False),
    "read_timeout_500": raising("get_order", TimeoutError("500"), after=False),
    "refund_times_out_after_executing": raising("refund_order", TimeoutError("t"), after=True),
    "refund_times_out_before_executing": raising("refund_order", TimeoutError("t"), after=False),
}


@pytest.mark.parametrize("fault", sorted(FAULTS))
async def test_a_fault_never_causes_a_second_refund_and_never_raises_other_errors(
    tmp_path: Path, fault: str
) -> None:
    env, llm = ToyEnv(), ScriptedLLM()
    faulty = FaultyTools(env.registry)
    jit_wrapped = build(tmp_path, env, llm)
    jit_wrapped._tools = faulty
    for order in ("8821", "7730"):
        await jit_wrapped.run(f"Refund order {order}")
    faulty.fault = FAULTS[fault]
    outcome: RunResult | OutcomeUnknown
    try:
        outcome = await jit_wrapped.run("Refund order 9001")
    except OutcomeUnknown as exc:
        outcome = exc
    assert env.refunds["9001"] <= 1
    assert env.refunds["8821"] == 1 and env.refunds["7730"] == 1
    assert faulty.fired == 1
    if isinstance(outcome, RunResult):
        assert outcome.path in ("compiled", "fallback")


@pytest.mark.parametrize("fault", ["dropped_key", "amount_as_string", "empty_dict"])
async def test_a_failed_guard_means_the_skill_runs_no_write(tmp_path: Path, fault: str) -> None:
    env, llm = ToyEnv(), ScriptedLLM()
    faulty = FaultyTools(env.registry)
    wrapped = build(tmp_path, env, llm)
    wrapped._tools = faulty
    for order in ("8821", "7730"):
        await wrapped.run(f"Refund order {order}")
    faulty.fault = FAULTS[fault]
    before = env.executed["refund_order"]
    result = await wrapped.run("Refund order 9001")
    assert result.path == "fallback"
    # Whatever the plain agent then chose to do, the compiled code itself ran no refund
    # before the guard failed: at most the agent's own single refund happened.
    assert env.executed["refund_order"] - before <= 1


async def test_schema_change_mid_stream_falls_back_to_the_plain_agent(tmp_path: Path) -> None:
    env, llm = ToyEnv(), ScriptedLLM()
    wrapped = build(tmp_path, env, llm)
    for order in ("8821", "7730"):
        await wrapped.run(f"Refund order {order}")
    specs: dict[str, ToolSpec] = env.registry._specs
    specs["refund_order"] = dataclasses.replace(specs["refund_order"], schema={"v": 2})
    result = await wrapped.run("Refund order 9001")
    assert result.path == "plain" and result.router_tokens == 0
    assert result.answer == "Refunded 275 for order 9001."
    assert env.refunds["9001"] == 1
