"""Tests for the findings of the final whole-branch review of milestone 2."""

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from agent_jit.compiler import compile_branched, compile_skill, load_skill, validate_source
from agent_jit.core import AgentJIT
from agent_jit.ir import Refusal, Reply, Trace
from agent_jit.runtime import Context, ExecFailure, GuardViolation
from agent_jit.stats import CircuitBreaker
from agent_jit.tools import ToolRegistry, ToolSpec
from tests.conftest import make_trace
from tests.toy_agent import ROUTE_TOKENS, ScriptedLLM, ToyEnv, refund_agent
from tests.unit.test_core import refunded


class AnyNameLLM(ScriptedLLM):
    """Routes Refund requests to whichever skill is listed first, whatever it is called."""

    def _route(self, prompt: str) -> Reply:
        request = prompt.rsplit("Request: ", 1)[1]
        order = re.search(r"Refund order (\d+)", request)
        name = re.search(r"- (skill_\d+):", prompt)
        body: dict[str, Any] = {"skill": None, "params": {}}
        if order and name:
            body = {"skill": name.group(1), "params": {"order_id": order.group(1)}}
        return Reply(json.dumps(body), tokens=ROUTE_TOKENS)


def test_decorators_and_annotations_on_run_are_rejected(two_refunds: list[Trace]) -> None:
    source = compile_skill(two_refunds, "refund").source
    (signature,) = re.findall(r"async def run\(.*\):", source)
    hostile = [
        source.replace(signature, '@__import__("builtins").print\n' + signature),
        source.replace(signature, signature.replace("):", ") -> __import__('os').getcwd():")),
        source.replace(signature, signature.replace("order_id", "order_id: __import__('os')")),
    ]
    for bad in hostile:
        with pytest.raises(ValueError, match="not allowed"):
            validate_source(bad)


def flow(order: str, kind: str, tool: str, locked_first: bool = False) -> Trace:
    steps: list[tuple[str, dict[str, Any], dict[str, Any], str]] = [
        ("get_order", {"order_id": order}, {"kind": kind}, "read"),
        ("lock_order", {"order_id": order}, {"ok": True}, "write"),
        (tool, {"order_id": order}, {"ok": True}, "write"),
    ]
    if locked_first:
        steps = [steps[1], steps[0], steps[2]]
    return make_trace(
        f"Handle order {order}", *steps, answer=f"Done {order}.", run_id=f"{kind}{order}"
    )


def shop_registry(ran: list[str], kind: str) -> ToolRegistry:
    registry = ToolRegistry()

    async def get_order(order_id: str) -> Mapping[str, str]:
        return {"kind": kind}

    def writer(name: str) -> Any:
        async def call(order_id: str) -> Mapping[str, bool]:
            ran.append(name)
            return {"ok": True}

        return call

    registry.register("get_order", get_order, {}, effect="read")
    for name in ("lock_order", "refund_order", "exchange_order"):
        registry.register(name, writer(name), {}, effect="write")
    return registry


@pytest.mark.parametrize("kind", ["gift", "Refund", ""])
async def test_no_write_runs_before_the_branch_value_is_known(kind: str) -> None:
    skill = compile_branched(
        [
            [flow("8821", "refund", "refund_order"), flow("7730", "refund", "refund_order")],
            [
                flow("5512", "exchange", "exchange_order"),
                flow("6603", "exchange", "exchange_order"),
            ],
        ],
        "handle",
    )
    ran: list[str] = []
    with pytest.raises((ExecFailure, GuardViolation)):
        await load_skill(skill)(Context(shop_registry(ran, kind)), order_id="9001")
    assert ran == []


async def test_a_known_branch_still_runs_the_shared_write_then_its_own() -> None:
    skill = compile_branched(
        [
            [flow("8821", "refund", "refund_order"), flow("7730", "refund", "refund_order")],
            [
                flow("5512", "exchange", "exchange_order"),
                flow("6603", "exchange", "exchange_order"),
            ],
        ],
        "handle",
    )
    ran: list[str] = []
    await load_skill(skill)(Context(shop_registry(ran, "exchange")), order_id="9001")
    assert ran == ["lock_order", "exchange_order"]


def test_a_write_before_the_branch_value_is_read_refuses() -> None:
    groups = [
        [
            flow("8821", "refund", "refund_order", True),
            flow("7730", "refund", "refund_order", True),
        ],
        [
            flow("5512", "exchange", "exchange_order", True),
            flow("6603", "exchange", "exchange_order", True),
        ],
    ]
    with pytest.raises(Refusal, match="before"):
        compile_branched(groups, "handle")


def test_two_candidate_discriminators_are_refused_as_ambiguous() -> None:
    def trace(order: str, kind: str, carrier: str, tool: str) -> Trace:
        return make_trace(
            f"Handle order {order}",
            ("get_order", {"order_id": order}, {"kind": kind, "carrier": carrier}, "read"),
            (tool, {"order_id": order}, {"ok": True}, "write"),
            answer=f"Done {order}.",
            run_id=f"{tool}{order}",
        )

    groups = [
        [
            trace("8821", "refund", "ups", "refund_order"),
            trace("7730", "refund", "ups", "refund_order"),
        ],
        [
            trace("5512", "exchange", "fedex", "exchange_order"),
            trace("6603", "exchange", "fedex", "exchange_order"),
        ],
    ]
    with pytest.raises(Refusal, match="ambiguous"):
        compile_branched(groups, "handle")


async def test_agents_sharing_a_breaker_and_skills_dir_do_not_disturb_each_other(
    tmp_path: Path,
) -> None:
    breaker = CircuitBreaker(window=2, min_runs=2, max_fallback_rate=0.4)
    skills = tmp_path / "skills"
    env_x, env_y = ToyEnv(), ToyEnv()
    env_x.refund_status.update({"9001": "pending_review", "9002": "pending_review"})
    wrapped_x = AgentJIT(tmp_path / "x.sqlite", 2, skills, breaker=breaker).wrap(
        refund_agent, AnyNameLLM(), env_x.registry, refunded
    )
    wrapped_y = AgentJIT(tmp_path / "y.sqlite", 2, skills, breaker=breaker).wrap(
        refund_agent, AnyNameLLM(), env_y.registry, refunded
    )
    for order in ("8821", "7730"):
        await wrapped_x.run(f"Refund order {order}")
        await wrapped_y.run(f"Refund order {order}")
    assert len(list(skills.glob("*.py"))) == 2  # neither overwrote the other's file
    for order in ("9001", "9002"):
        assert (await wrapped_x.run(f"Refund order {order}")).path == "fallback"
    assert (await wrapped_y.run("Refund order 9001")).path == "compiled"


class SpecsHidden:
    """A tool caller whose specs() is empty although spec(name) resolves every tool."""

    def __init__(self, inner: ToolRegistry) -> None:
        self._inner = inner

    def specs(self) -> tuple[ToolSpec, ...]:
        return ()

    def spec(self, name: str) -> ToolSpec:
        return self._inner.spec(name)

    async def call(self, name: str, args: Mapping[str, Any]) -> Any:
        return await self._inner.call(name, args)


async def test_a_tool_known_by_spec_but_not_listed_still_compiles(tmp_path: Path) -> None:
    env = ToyEnv()
    wrapped = AgentJIT(tmp_path / "j.sqlite", 2, tmp_path / "skills").wrap(
        refund_agent, ScriptedLLM(), SpecsHidden(env.registry), refunded
    )
    for order in ("8821", "7730"):
        await wrapped.run(f"Refund order {order}")
    assert (await wrapped.run("Refund order 9001")).path == "compiled"
    assert wrapped.disabled == ()
