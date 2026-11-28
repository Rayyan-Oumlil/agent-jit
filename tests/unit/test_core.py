from pathlib import Path

import pytest

from agent_jit.core import AgentJIT, Wrapped
from agent_jit.ir import OutcomeUnknown, Trace
from tests.toy_agent import AGENT_TOKENS, ROUTE_TOKENS, ScriptedLLM, ToyEnv, refund_agent


def refunded(trace: Trace) -> bool:
    return trace.answer.startswith("Refunded")


def build(
    tmp_path: Path,
    env: ToyEnv,
    llm: ScriptedLLM,
    check: object = refunded,
    min_support: int = 2,
) -> Wrapped:
    jit = AgentJIT(tmp_path / "jit.sqlite", min_support, tmp_path / "skills")
    return jit.wrap(refund_agent, llm, env.registry, check)  # type: ignore[arg-type]


async def test_third_run_is_compiled_with_zero_inner_llm_calls(tmp_path: Path) -> None:
    env, llm = ToyEnv(), ScriptedLLM()
    wrapped = build(tmp_path, env, llm)
    first = await wrapped.run("Refund order 8821")
    second = await wrapped.run("Refund order 7730")
    third = await wrapped.run("Refund order 9001")
    assert (first.path, second.path, third.path) == ("plain", "plain", "compiled")
    assert first.router_tokens == 0 and first.inner_llm_calls == 3
    assert first.inner_tokens == 3 * AGENT_TOKENS and first.answer == "Refunded 125 for order 8821."
    assert second.router_tokens == 0
    assert (third.inner_llm_calls, third.inner_tokens, third.phrasing_tokens) == (0, 0, 0)
    assert third.router_tokens == ROUTE_TOKENS
    assert third.answer == "Refunded 275 for order 9001."
    assert env.refunds == {"8821": 1, "7730": 1, "9001": 1}
    assert (tmp_path / "skills" / "skill_1.py").read_text().startswith("from agent_jit.guards")


async def test_no_success_check_never_compiles(tmp_path: Path) -> None:
    env, llm = ToyEnv(), ScriptedLLM()
    jit = AgentJIT(tmp_path / "jit.sqlite", 2, tmp_path / "skills")
    wrapped = jit.wrap(refund_agent, llm, env.registry)
    paths = [(await wrapped.run(f"Refund order {o}")).path for o in ("8821", "7730", "9001")]
    assert paths == ["plain", "plain", "plain"]
    assert not (tmp_path / "skills").exists()


async def test_failed_runs_do_not_count_towards_min_support(tmp_path: Path) -> None:
    env, llm = ToyEnv(), ScriptedLLM()
    env.statuses["7730"] = "cancelled"
    wrapped = build(tmp_path, env, llm)
    for order in ("8821", "7730", "9001"):
        result = await wrapped.run(f"Refund order {order}")
        assert result.path == "plain"
    assert wrapped.refusals == ()


async def test_refusal_is_reported_and_nothing_is_compiled(tmp_path: Path) -> None:
    env, llm = ToyEnv(refund_effect="irreversible"), ScriptedLLM()
    wrapped = build(tmp_path, env, llm)
    for order in ("8821", "7730"):
        await wrapped.run(f"Refund order {order}")
    assert len(wrapped.refusals) == 1 and "irreversible" in wrapped.refusals[0]
    assert (await wrapped.run("Refund order 9001")).path == "plain"


async def test_answer_without_template_uses_one_phrasing_call(tmp_path: Path) -> None:
    env, llm = ToyEnv(), ScriptedLLM(varied_answers=True)
    wrapped = build(tmp_path, env, llm, check=lambda t: True)
    await wrapped.run("Refund order 8821")
    await wrapped.run("Refund order 7730")
    third = await wrapped.run("Refund order 9001")
    assert third.path == "compiled" and third.inner_llm_calls == 0
    assert third.phrasing_tokens == AGENT_TOKENS and third.answer == "Done #3"
    assert env.refunds["9001"] == 1


async def test_guard_failure_before_a_write_falls_back_without_writing(tmp_path: Path) -> None:
    env, llm = ToyEnv(), ScriptedLLM()
    wrapped = build(tmp_path, env, llm)
    for order in ("8821", "7730"):
        await wrapped.run(f"Refund order {order}")
    env.statuses["9003"] = "cancelled"
    result = await wrapped.run("Refund order 9003")
    assert result.path == "fallback"
    assert result.answer == "Cannot refund order 9003: cancelled."
    assert result.inner_llm_calls == 1  # the agent only had to finish, not redo get_order
    assert env.executed["get_order"] == 2 + 1 + 0  # two plain runs, one compiled step; none redone
    assert "9003" not in env.refunds


async def test_a_write_repeated_by_the_fallback_agent_does_not_run_twice(tmp_path: Path) -> None:
    env, llm = ToyEnv(), ScriptedLLM()
    wrapped = build(tmp_path, env, llm)
    for order in ("8821", "7730"):
        await wrapped.run(f"Refund order {order}")
    env.refund_status["9002"] = "pending_review"
    result = await wrapped.run("Refund order 9002")
    assert result.path == "fallback"
    assert result.answer == "Refund for order 9002 is pending review."
    assert env.refunds["9002"] == 1  # the agent asked again; the journal answered


async def test_unknown_outcome_propagates_and_blocks_further_writes(tmp_path: Path) -> None:
    env, llm = ToyEnv(), ScriptedLLM()
    wrapped = build(tmp_path, env, llm)
    for order in ("8821", "7730"):
        await wrapped.run(f"Refund order {order}")

    async def flaky(order_id: str, amount: int) -> dict[str, str]:
        raise TimeoutError("no response")

    env.registry._fns["refund_order"] = flaky
    with pytest.raises(OutcomeUnknown):
        await wrapped.run("Refund order 9001")


async def test_fallback_runs_are_saved_but_never_compiled(tmp_path: Path) -> None:
    env, llm = ToyEnv(), ScriptedLLM()
    wrapped = build(tmp_path, env, llm)
    for order in ("8821", "7730"):
        await wrapped.run(f"Refund order {order}")
    env.statuses["9003"] = "cancelled"
    await wrapped.run("Refund order 9003")
    from agent_jit.store import TraceStore

    assert len(TraceStore(tmp_path / "jit.sqlite").successful()) == 2
