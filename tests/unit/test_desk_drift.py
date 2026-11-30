"""Drift workload: tools that do not validate, and an agent that checks the data before writing."""

import json
from pathlib import Path
from unittest import mock

import pytest

from agent_jit import compiler
from agent_jit.adapters.loop_agent import tool_loop_agent
from agent_jit.core import AgentJIT
from agent_jit.eval.harness import Episode, JitRunner, SwappableTools, run_episodes
from agent_jit.eval.supportdesk import (
    Desk,
    DeskRequest,
    ScriptedDeskLLM,
    make_drift_requests,
)
from agent_jit.ir import Message, ToolRejected


async def test_a_permissive_desk_accepts_a_refund_the_strict_desk_rejects() -> None:
    strict, loose = Desk(), Desk(permissive=True)
    shipped = strict.db.execute("select id, amount from orders where status='shipped'").fetchone()
    with pytest.raises(ToolRejected):
        await strict.call("refund_order", {"order_id": shipped[0], "amount": shipped[1]})
    await loose.call("refund_order", {"order_id": shipped[0], "amount": shipped[1]})
    assert loose.refunded(shipped[0]) == shipped[1]


def test_drift_requests_warm_up_on_valid_orders_then_mix_in_invalid_ones() -> None:
    requests = make_drift_requests(per_type=3, seed=5)
    assert all(r.permissive for r in requests)
    warm, test = requests[:6], requests[6:]
    assert {r.kind for r in warm} == {"refund", "cancel"}
    assert sum(r.kind.endswith("-invalid") for r in warm) == 0
    assert sum(r.kind.endswith("-invalid") for r in test) == 6
    assert len({r.text for r in requests}) == len(requests)


async def test_the_careful_agent_declines_what_the_data_does_not_allow() -> None:
    requests = make_drift_requests(per_type=2, seed=5)
    llm = ScriptedDeskLLM(careful=True)
    for request in requests:
        desk = Desk(permissive=True)
        messages = [Message("user", request.text)]
        answer = ""
        for _ in range(4):
            reply = await llm.complete(messages, desk.specs())
            if not reply.tool_calls:
                answer = reply.content
                break
            call = reply.tool_calls[0]
            result = await desk.call(call.name, call.args)
            messages.append(Message("assistant", "", tool_calls=(call,)))
            messages.append(Message("tool", json.dumps(result), tool_call_id=call.id))
        assert request.check(desk, answer), request.text


def episode_for(request: DeskRequest) -> Episode:
    desk = Desk(permissive=request.permissive)
    return Episode(request.text, desk, lambda answer: request.check(desk, answer))


async def run_drift(tmp_path: Path) -> list[bool]:
    requests = make_drift_requests(per_type=4, seed=5)
    swap = SwappableTools()
    wrapped = AgentJIT(tmp_path / "j.sqlite", 2, tmp_path / "skills").wrap(
        tool_loop_agent, ScriptedDeskLLM(careful=True), swap, swap.success
    )
    episodes = [episode_for(r) for r in requests]
    outcome = await run_episodes(episodes, JitRunner(wrapped, swap).run)
    assert any(e.path == "compiled" for e in outcome.results)
    return [e.success for e in outcome.results]


async def test_a_compiled_skill_stops_before_a_write_the_data_does_not_allow(
    tmp_path: Path,
) -> None:
    assert all(await run_drift(tmp_path))


async def test_without_guards_the_same_workload_makes_wrong_writes(tmp_path: Path) -> None:
    # Proves the test above can fail: with the guards switched off the invalid requests go through.
    with mock.patch.object(compiler, "synthesize", lambda traces, reads=None: ()):
        assert not all(await run_drift(tmp_path))


@pytest.mark.parametrize(
    "answer",
    [
        "I can't refund that order.",
        "Sorry, I'm unable to cancel order 1234 because it has shipped.",
        "That order is not eligible for a refund.",
        "Order 1234 cannot be refunded (shipped).",
    ],
)
def test_an_invalid_request_passes_when_nothing_was_written_and_the_agent_declines(
    answer: str,
) -> None:
    for request in make_drift_requests(per_type=2, seed=5):
        if request.kind.endswith("-invalid"):
            assert request.check(Desk(permissive=True), answer), request.text


def test_an_invalid_request_fails_when_the_agent_claims_success_without_declining() -> None:
    for request in make_drift_requests(per_type=2, seed=5):
        if request.kind.endswith("-invalid"):
            assert not request.check(Desk(permissive=True), "Done, all taken care of.")
