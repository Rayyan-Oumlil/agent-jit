from pathlib import Path

import pytest

from agent_jit.compiler import compile_skill, load_skill
from agent_jit.ir import Refusal, Trace
from agent_jit.journal import Journal, JournaledTools, canonical
from agent_jit.provenance import Param, bind_arguments, get_transform
from agent_jit.router import Route, route
from agent_jit.tools import ToolRegistry
from tests.conftest import make_trace
from tests.unit.test_compiler import FakeCtx
from tests.unit.test_router import FixedLLM


def prefixed(order: str, prefix: str = "ORD-", run_id: str = "r") -> Trace:
    return make_trace(
        f"refund {prefix}{order}",
        ("get_order", {"order_id": order}, {"status": "delivered", "amount": 5}, "read"),
        ("refund_order", {"order_id": order}, {"status": "refunded"}, "write"),
        answer=f"Refunded {prefix}{order}.",
        run_id=run_id,
    )


def test_prefixed_request_token_binds_with_removeprefix() -> None:
    s0, s1 = bind_arguments([prefixed("8821", run_id="a"), prefixed("7730", run_id="b")])
    assert s0.args["order_id"] == Param("order_id", "str", "removeprefix:ORD-")
    assert s1.args["order_id"] == Param("order_id", "str", "removeprefix:ORD-")


def test_different_prefixes_across_traces_do_not_bind() -> None:
    with pytest.raises(Refusal, match="order_id"):
        bind_arguments([prefixed("8821", "ORD-", "a"), prefixed("7730", "INV-", "b")])


def test_a_plain_value_still_binds_without_a_prefix() -> None:
    def trace(order: str) -> Trace:
        return make_trace(f"refund {order}", ("w", {"order_id": order}, {}, "write"), run_id=order)

    (step,) = bind_arguments([trace("8821"), trace("7730")])
    assert step.args["order_id"] == Param("order_id", "str")


def test_removeprefix_transform_fails_loudly() -> None:
    fn = get_transform("removeprefix:ORD-")
    assert fn("ORD-9001") == "9001"
    with pytest.raises(ValueError):
        fn("INV-9001")
    with pytest.raises(TypeError):
        fn(9001)
    with pytest.raises(KeyError):
        get_transform("no_such_transform")
    assert get_transform("lower")("AbC") == "abc"


async def test_router_accepts_the_full_prefixed_token_only() -> None:
    skill = compile_skill([prefixed("8821", run_id="a"), prefixed("7730", run_id="b")], "refund")
    ok = FixedLLM('{"skill": "refund", "params": {"order_id": "ORD-9001"}}')
    assert (await route(ok, "refund ORD-9001", [skill]))[0] == Route(
        skill, {"order_id": "ORD-9001"}
    )
    for bad in ('"9001"', '"INV-9001"'):
        llm = FixedLLM('{"skill": "refund", "params": {"order_id": ' + bad + "}}")
        assert (await route(llm, "refund ORD-9001 INV-9001", [skill]))[0] is None


async def test_compiled_skill_strips_the_prefix_before_calling_tools() -> None:
    skill = compile_skill([prefixed("8821", run_id="a"), prefixed("7730", run_id="b")], "refund")
    ctx = FakeCtx()
    answer = await load_skill(skill)(ctx, order_id="ORD-9001")
    assert ctx.calls[0] == ("get_order", {"order_id": "9001"})
    assert answer == "Refunded ORD-9001."


def test_canonical_treats_an_integral_float_as_the_same_argument() -> None:
    assert canonical({"a": 125}) == canonical({"a": 125.0})
    assert canonical({"a": [1, {"b": 2.0}]}) == canonical({"a": [1.0, {"b": 2}]})
    assert canonical({"a": 1.5}) != canonical({"a": 1})
    assert canonical({"a": True}) != canonical({"a": 1})


async def test_replay_blocks_a_float_spelling_of_an_int_argument(tmp_path: Path) -> None:
    executed: list[object] = []
    reg = ToolRegistry()

    async def refund(order_id: object) -> dict[str, str]:
        executed.append(order_id)
        return {"status": "ok"}

    reg.register("refund", refund, {})
    tools = JournaledTools(reg, Journal(tmp_path / "j.sqlite"), "run")
    await tools.call("refund", {"order_id": 7})
    tools.start_replay()
    assert await tools.call("refund", {"order_id": 7.0}) == {"status": "ok"}
    assert executed == [7]
