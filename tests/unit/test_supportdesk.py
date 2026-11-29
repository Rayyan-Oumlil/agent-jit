"""The support-desk workload: tools that change only what they should, and honest checks."""

import re
from pathlib import Path

import pytest

from agent_jit.adapters.loop_agent import tool_loop_agent
from agent_jit.core import AgentJIT
from agent_jit.eval.harness import Episode, JitRunner, SwappableTools, run_episodes
from agent_jit.eval.supportdesk import Desk, DeskRequest, ScriptedDeskLLM, make_requests
from agent_jit.ir import ToolRejected


def order_with(desk: Desk, status: str) -> str:
    row = desk.db.execute("select id from orders where status = ? limit 1", (status,)).fetchone()
    return str(row[0])


async def test_refund_is_refused_unless_the_order_was_delivered_and_changes_nothing() -> None:
    desk = Desk()
    shipped = order_with(desk, "shipped")
    with pytest.raises(ToolRejected):
        await desk.call("refund_order", {"order_id": shipped, "amount": 10})
    assert desk.refunded(shipped) == 0


async def test_refund_full_amount_once_only() -> None:
    desk = Desk()
    oid = order_with(desk, "delivered")
    amount = (await desk.call("get_order", {"order_id": oid}))["amount"]
    await desk.call("refund_order", {"order_id": oid, "amount": amount})
    assert desk.refunded(oid) == amount
    with pytest.raises(ToolRejected):
        await desk.call("refund_order", {"order_id": oid, "amount": amount})
    with pytest.raises(ToolRejected):
        await desk.call(
            "refund_order", {"order_id": order_with(desk, "delivered"), "amount": 10**6}
        )


async def test_cancel_only_when_processing() -> None:
    desk = Desk()
    with pytest.raises(ToolRejected):
        await desk.call("cancel_order", {"order_id": order_with(desk, "delivered")})
    oid = order_with(desk, "processing")
    await desk.call("cancel_order", {"order_id": oid})
    assert desk.status(oid) == "cancelled"


async def test_notify_requires_a_shipped_order_of_that_customer() -> None:
    desk = Desk()
    oid = order_with(desk, "shipped")
    owner = desk.db.execute("select customer_id from orders where id = ?", (oid,)).fetchone()[0]
    other = desk.db.execute("select id from customers where id != ? limit 1", (owner,)).fetchone()[
        0
    ]
    with pytest.raises(ToolRejected):
        await desk.call("notify_shipped", {"customer_id": other, "order_id": oid})
    assert desk.notified(owner, oid) is False
    await desk.call("notify_shipped", {"customer_id": owner, "order_id": oid})
    assert desk.notified(owner, oid) is True


async def test_unknown_customer_and_order_are_rejected() -> None:
    desk = Desk()
    with pytest.raises(ToolRejected):
        await desk.call("find_customer", {"name": "Nobody"})
    with pytest.raises(ToolRejected):
        await desk.call("get_order", {"order_id": "0000"})


async def test_each_desk_is_independent() -> None:
    first, second = Desk(), Desk()
    oid = order_with(first, "processing")
    await first.call("cancel_order", {"order_id": oid})
    assert second.status(oid) == "processing"


def test_requests_are_deterministic_balanced_and_contain_their_parameters() -> None:
    a, b = make_requests(4, seed=3), make_requests(4, seed=3)
    assert [r.text for r in a] == [r.text for r in b]
    assert [r.text for r in a] != [r.text for r in make_requests(4, seed=4)]
    assert len(a) == 24
    kinds = [r.kind for r in a]
    assert {k: kinds.count(k) for k in set(kinds)} == {k: 4 for k in set(kinds)}
    assert len(set(kinds)) == 6
    assert len({r.text for r in a}) == 24
    for r in a:
        assert re.search(r"\b\d{4}\b", r.text) or r.kind in {"email", "count"}


def test_checks_fail_when_nothing_was_done() -> None:
    for request in make_requests(2, seed=1):
        assert request.check(Desk(), "") is False, request.kind


async def test_the_scripted_policy_passes_every_check() -> None:
    for request in make_requests(3, seed=2):
        desk = Desk()
        answer = await tool_loop_agent(request.text, ScriptedDeskLLM(), desk, [])
        assert request.check(desk, answer), (request.kind, request.text, answer)


def episode_for(request: DeskRequest) -> Episode:
    desk = Desk()
    return Episode(request.text, desk, lambda answer: request.check(desk, answer))


async def test_scripted_policy_end_to_end_with_the_jit(tmp_path: Path) -> None:
    requests = make_requests(4, seed=5)
    swap = SwappableTools()
    wrapped = AgentJIT(tmp_path / "j.sqlite", 2, tmp_path / "skills").wrap(
        tool_loop_agent, ScriptedDeskLLM(), swap, swap.success
    )
    episodes = [episode_for(r) for r in requests]
    outcome = await run_episodes(episodes, JitRunner(wrapped, swap).run)
    assert all(e.success for e in outcome.results)
    by_kind: dict[str, list[str]] = {}
    for r, e in zip(requests, outcome.results, strict=True):
        by_kind.setdefault(r.kind, []).append(e.path)
    assert any("compiled" in paths for paths in by_kind.values())
    assert wrapped.problems == ()
