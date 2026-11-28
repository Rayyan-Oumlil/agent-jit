import dataclasses
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from agent_jit.core import AgentJIT, Wrapped
from agent_jit.ir import Message, Reply, Trace
from agent_jit.slicer import slice_trace
from agent_jit.stats import CircuitBreaker
from agent_jit.tools import LLMClient, ToolCaller, ToolRegistry, ToolSpec
from tests.toy_agent import AGENT_TOKENS, ROUTE_TOKENS, ScriptedLLM, ToyEnv, refund_agent
from tests.unit.test_core import build, refunded


class ZeroTokenLLM(ScriptedLLM):
    async def complete(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> Reply:
        return dataclasses.replace(await super().complete(messages, tools), tokens=0)


def changed_schema(env: ToyEnv) -> None:
    specs: dict[str, ToolSpec] = env.registry._specs
    specs["get_order"] = dataclasses.replace(specs["get_order"], schema={"changed": True})


async def test_schema_change_stops_routing_and_old_traces_do_not_recompile(tmp_path: Path) -> None:
    env, llm = ToyEnv(), ScriptedLLM()
    wrapped = build(tmp_path, env, llm)
    for order in ("8821", "7730"):
        await wrapped.run(f"Refund order {order}")
    assert (await wrapped.run("Refund order 9001")).path == "compiled"
    changed_schema(env)
    after = await wrapped.run("Refund order 9002")
    assert after.path == "plain" and after.router_tokens == 0
    assert len(wrapped.disabled) == 1 and "schema" in wrapped.disabled[0]
    assert not (tmp_path / "skills" / "skill_2.py").exists()  # one fresh trace is not enough
    await wrapped.run("Refund order 9003")
    assert (tmp_path / "skills" / "skill_2.py").exists()
    assert not (tmp_path / "skills" / "skill_1.py").exists()  # the stale skill is replaced


async def test_tripped_skill_is_not_offered_to_the_router(tmp_path: Path) -> None:
    env, llm = ToyEnv(), ScriptedLLM()
    env.refund_status.update({"9001": "pending_review", "9002": "pending_review"})
    breaker = CircuitBreaker(window=2, min_runs=2, max_fallback_rate=0.4)
    jit = AgentJIT(tmp_path / "jit.sqlite", 2, tmp_path / "skills", breaker=breaker)
    wrapped = jit.wrap(refund_agent, llm, env.registry, refunded)
    for order in ("8821", "7730"):
        await wrapped.run(f"Refund order {order}")
    paths = [(await wrapped.run(f"Refund order {o}")).path for o in ("9001", "9002")]
    assert paths == ["fallback", "fallback"]
    after = await wrapped.run("Refund order 9003")
    assert after.path == "plain" and after.router_tokens == 0
    assert len(wrapped.disabled) == 1 and "breaker" in wrapped.disabled[0]


async def test_roi_gate_skips_zero_token_runs_and_reports_why(tmp_path: Path) -> None:
    env, llm = ToyEnv(), ZeroTokenLLM()
    wrapped = build(tmp_path, env, llm)
    for order in ("8821", "7730", "9001"):
        assert (await wrapped.run(f"Refund order {order}")).path == "plain"
    assert len(wrapped.skipped) == 1 and "router estimate" in wrapped.skipped[0]
    assert not (tmp_path / "skills").exists()


async def test_explicit_router_estimate_overrides_the_default(tmp_path: Path) -> None:
    env, llm = ToyEnv(), ScriptedLLM()
    jit = AgentJIT(tmp_path / "jit.sqlite", 2, tmp_path / "skills", router_token_estimate=10_000)
    wrapped = jit.wrap(refund_agent, llm, env.registry, refunded)
    for order in ("8821", "7730"):
        await wrapped.run(f"Refund order {order}")
    assert len(wrapped.skipped) == 1


async def test_stats_split_router_inner_and_phrasing_tokens(tmp_path: Path) -> None:
    env, llm = ToyEnv(), ScriptedLLM(varied_answers=True)
    wrapped = build(tmp_path, env, llm, check=lambda t: True)
    for order in ("8821", "7730", "9001"):
        await wrapped.run(f"Refund order {order}")
    s = wrapped.stats
    assert (s.plain, s.compiled, s.fallback) == (2, 1, 0)
    assert s.inner_tokens == 2 * 3 * AGENT_TOKENS
    assert s.router_tokens == ROUTE_TOKENS
    assert s.phrasing_tokens == AGENT_TOKENS
    assert s.compile_tokens == 0


async def test_groups_are_not_resliced_on_every_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str] = []

    def counting(trace: Trace) -> Trace:
        seen.append(trace.run_id)
        return slice_trace(trace)

    monkeypatch.setattr("agent_jit.core.slice_trace", counting)
    env, llm = ToyEnv(), ScriptedLLM()
    wrapped = build(tmp_path, env, llm)
    for order in ("8821", "7730", "9001", "9002", "9003"):
        await wrapped.run(f"Refund order {order}")
    assert len(seen) == 2  # once per successful plain run, never for compiled ones


# ----------------------------------------------------------------------- families

KINDS = {"8821": "refund", "7730": "refund", "9001": "refund"}
KINDS.update({"5512": "exchange", "6603": "exchange", "9002": "exchange"})


class ShopEnv:
    def __init__(self) -> None:
        self.refunds: dict[str, int] = {}
        self.exchanges: dict[str, int] = {}
        self.registry = ToolRegistry()

        async def get_order(order_id: str) -> dict[str, Any]:
            return {"kind": KINDS.get(order_id, "refund"), "amount": 100 + int(order_id) % 7}

        async def refund_order(order_id: str, amount: int) -> dict[str, Any]:
            self.refunds[order_id] = self.refunds.get(order_id, 0) + 1
            return {"status": "refunded"}

        async def exchange_order(order_id: str) -> dict[str, Any]:
            self.exchanges[order_id] = self.exchanges.get(order_id, 0) + 1
            return {"status": "exchanging"}

        self.registry.register("get_order", get_order, {}, effect="read")
        self.registry.register("refund_order", refund_order, {}, effect="write")
        self.registry.register("exchange_order", exchange_order, {}, effect="write")


class ShopLLM:
    """Routes to the first listed skill unless told to decline; agent calls cost 60 tokens."""

    def __init__(self) -> None:
        self.decline = False

    async def complete(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> Reply:
        first = messages[0].content
        if first.startswith("You route"):
            request = first.rsplit("Request: ", 1)[1]
            skill = re.search(r"- (skill_\d+):", first)
            order = re.search(r"(\d{4})", request)
            if self.decline or skill is None or order is None:
                return Reply('{"skill": null, "params": {}}', tokens=20)
            name, oid = skill.group(1), order.group(1)
            return Reply(f'{{"skill": "{name}", "params": {{"order_id": "{oid}"}}}}', tokens=20)
        return Reply("working", tokens=60)


async def shop_agent(
    request: str, llm: LLMClient, tools: ToolCaller, history: Sequence[Message]
) -> str:
    await llm.complete([Message("user", request)], [])
    await llm.complete([Message("user", request)], [])
    order = re.search(r"(\d{4})", request)
    assert order is not None
    order_id = order.group(1)
    found = await tools.call("get_order", {"order_id": order_id})
    if request.startswith("Status"):
        return f"Status of {order_id}: {found['kind']}."
    if found["kind"] == "refund":
        await tools.call("refund_order", {"order_id": order_id, "amount": found["amount"]})
        return f"Refunded {found['amount']} for order {order_id}."
    await tools.call("exchange_order", {"order_id": order_id})
    return f"Exchange started for order {order_id}."


def shop(tmp_path: Path) -> tuple[Wrapped, ShopEnv, ShopLLM]:
    env, llm = ShopEnv(), ShopLLM()
    jit = AgentJIT(tmp_path / "jit.sqlite", 2, tmp_path / "skills")
    return jit.wrap(shop_agent, llm, env.registry, lambda t: True), env, llm


async def test_two_request_kinds_become_one_branched_skill(tmp_path: Path) -> None:
    wrapped, env, llm = shop(tmp_path)
    for order in ("8821", "7730"):
        await wrapped.run(f"Handle order {order}")
    assert (tmp_path / "skills" / "skill_1.py").exists()
    llm.decline = True
    for order in ("5512", "6603"):
        assert (await wrapped.run(f"Handle order {order}")).path == "plain"
    assert (tmp_path / "skills" / "skill_2.py").exists()
    assert not (tmp_path / "skills" / "skill_1.py").exists()
    llm.decline = False
    refund = await wrapped.run("Handle order 9001")
    exchange = await wrapped.run("Handle order 9002")
    assert (refund.path, exchange.path) == ("compiled", "compiled")
    assert refund.answer.startswith("Refunded") and exchange.answer.startswith("Exchange started")
    assert env.refunds["9001"] == 1 and "9001" not in env.exchanges
    assert env.exchanges["9002"] == 1 and "9002" not in env.refunds
    assert "GUARDS_1" in (tmp_path / "skills" / "skill_2.py").read_text()


async def test_strict_prefix_group_is_refused_as_ambiguous(tmp_path: Path) -> None:
    wrapped, env, llm = shop(tmp_path)
    for order in ("8821", "7730"):
        await wrapped.run(f"Handle order {order}")
    llm.decline = True
    for order in ("5512", "6603"):
        await wrapped.run(f"Status {order}")
    assert any("ambiguous" in r for r in wrapped.refusals)
    assert (tmp_path / "skills" / "skill_1.py").exists()
    assert not (tmp_path / "skills" / "skill_2.py").exists()
