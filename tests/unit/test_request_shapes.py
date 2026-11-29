"""A skill that writes only runs for requests shaped like the ones it was learned from."""

import json
from collections.abc import Sequence

import pytest

from agent_jit.compiler import CompiledSkill, compile_branched, compile_skill
from agent_jit.ir import Message, Reply, Trace
from agent_jit.provenance import Param, bind_arguments, request_shape
from agent_jit.router import route
from agent_jit.tools import ToolSpec
from tests.conftest import make_trace


def refund(order: str, text: str | None = None) -> Trace:
    return make_trace(
        text or f"Refund order {order}.",
        ("get_order", {"order_id": order}, {"amount": 5}, "read"),
        ("refund_order", {"order_id": order, "amount": 5}, {"status": "ok"}, "write"),
        answer=f"Refunded order {order}.",
        run_id=order,
    )


def show(order: str) -> Trace:
    return make_trace(
        f"Show order {order}.",
        ("get_order", {"order_id": order}, {"amount": int(order[:2])}, "read"),
        answer=f"Order {order} is {int(order[:2])}.",
        run_id=f"s{order}",
    )


class ChosenLLM:
    """A router that always picks the named skill and copies the given parameters."""

    def __init__(self, skill: str, params: dict[str, str]) -> None:
        self.body = json.dumps({"skill": skill, "params": params})

    async def complete(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> Reply:
        return Reply(self.body, tokens=3)


def skills() -> tuple[CompiledSkill, CompiledSkill]:
    return (
        compile_skill([refund("8821"), refund("7730")], "skill_1"),
        compile_skill([show("8821"), show("7730")], "skill_2"),
    )


def test_param_records_the_request_text_it_was_found_in() -> None:
    bound = bind_arguments([refund("8821"), refund("7730")])
    param = bound[0].args["order_id"]
    assert isinstance(param, Param)
    assert param.texts == ("8821", "7730")


def test_a_compiled_skill_knows_its_request_shapes_and_whether_it_writes() -> None:
    write_skill, read_skill = skills()
    assert write_skill.request_shapes == ("refund order {order_id}",)
    assert write_skill.has_writes
    assert read_skill.request_shapes == ("show order {order_id}",)
    assert not read_skill.has_writes


async def test_a_write_skill_is_not_run_for_a_differently_shaped_request() -> None:
    write_skill, _ = skills()
    llm = ChosenLLM("skill_1", {"order_id": "9001"})
    routed, _ = await route(llm, "Cancel order 9001.", [write_skill])
    assert routed is None


async def test_a_write_skill_is_run_for_a_request_with_its_shape() -> None:
    write_skill, _ = skills()
    routed, _ = await route(
        ChosenLLM("skill_1", {"order_id": "9001"}), "Refund order 9001.", [write_skill]
    )
    assert routed is not None and routed.params == {"order_id": "9001"}


async def test_shape_comparison_ignores_case_and_extra_spaces() -> None:
    write_skill, _ = skills()
    llm = ChosenLLM("skill_1", {"order_id": "9001"})
    routed, _ = await route(llm, "REFUND   order 9001.", [write_skill])
    assert routed is not None


async def test_a_read_only_skill_is_still_routed_by_the_model_alone() -> None:
    _, read_skill = skills()
    llm = ChosenLLM("skill_2", {"order_id": "9001"})
    routed, _ = await route(llm, "What is going on with order 9001?", [read_skill])
    assert routed is not None


def test_a_branched_skill_collects_the_shapes_of_every_group() -> None:
    def flow(order: str, kind: str, tool: str, verb: str) -> Trace:
        return make_trace(
            f"{verb} order {order}.",
            ("get_order", {"order_id": order}, {"kind": kind}, "read"),
            (tool, {"order_id": order}, {"ok": True}, "write"),
            answer=f"Done {order}.",
            run_id=f"{kind}{order}",
        )

    skill = compile_branched(
        [
            [
                flow("8821", "refund", "refund_order", "Handle"),
                flow("7730", "refund", "refund_order", "Handle"),
            ],
            [
                flow("5512", "exchange", "exchange_order", "Fix"),
                flow("6603", "exchange", "exchange_order", "Fix"),
            ],
        ],
        "handle",
    )
    assert skill.request_shapes == ("fix order {order_id}", "handle order {order_id}")
    assert skill.has_writes


async def test_a_write_skill_ignores_punctuation_but_not_extra_words() -> None:
    write_skill, _ = skills()
    llm = ChosenLLM("skill_1", {"order_id": "9001"})
    assert (await route(llm, "refund order 9001!", [write_skill]))[0] is not None
    assert (await route(llm, "Refund order 9001, please", [write_skill]))[0] is None
    assert (await route(llm, "Do not refund order 9001", [write_skill]))[0] is None
    assert (await route(llm, "(9001)", [write_skill]))[0] is None


async def test_a_multiword_value_for_a_single_token_parameter_is_not_routed() -> None:
    write_skill, _ = skills()
    request = "Refund order 9001 and cancel order 5555"
    llm = ChosenLLM("skill_1", {"order_id": "9001 and cancel order 5555"})
    assert (await route(llm, request, [write_skill]))[0] is None


async def test_a_parameter_may_span_as_many_words_as_it_did_when_learned() -> None:
    def greet(name: str) -> Trace:
        return make_trace(
            f"Greet {name}",
            ("greet", {"name": name}, {"ok": True}, "write"),
            answer=f"Greeted {name}.",
            run_id=name,
        )

    skill = compile_skill([greet("Ada Lovelace"), greet("Grace Hopper")], "greet")
    llm = ChosenLLM("greet", {"name": "Alan Turing"})
    assert (await route(llm, "Greet Alan Turing", [skill]))[0] is not None
    one_word = ChosenLLM("greet", {"name": "Alan"})
    assert (await route(one_word, "Greet Alan", [skill]))[0] is None
    long = ChosenLLM("greet", {"name": "Alan Mathison Turing"})
    assert (await route(long, "Greet Alan Mathison Turing", [skill]))[0] is None


def test_overlapping_parameter_spans_have_no_shape() -> None:
    with pytest.raises(ValueError, match="overlap"):
        request_shape("Refund order 9001", [("a", "order 9001"), ("b", "9001")])


async def test_a_value_with_characters_the_learned_values_never_had_is_not_routed() -> None:
    write_skill, _ = skills()  # order ids learned as digits only
    for smuggled in ("9001;cancel-order-5555", "A9001", "9001,5555", "9001 "):
        llm = ChosenLLM("skill_1", {"order_id": smuggled})
        assert (await route(llm, f"Refund order {smuggled}", [write_skill]))[0] is None, smuggled
    assert (
        await route(ChosenLLM("skill_1", {"order_id": "5555"}), "Refund order 5555", [write_skill])
    )[0]


async def test_prefixed_ids_and_names_keep_their_own_alphabet() -> None:
    def tag(order: str) -> Trace:
        return make_trace(
            f"Close ticket {order}",
            ("close", {"ticket": order}, {"ok": True}, "write"),
            answer=f"Closed {order}.",
            run_id=order,
        )

    skill = compile_skill([tag("ORD-9001"), tag("ORD-7730")], "close")
    ok = ChosenLLM("close", {"ticket": "ORD-5555"})
    assert (await route(ok, "Close ticket ORD-5555", [skill]))[0] is not None
    underscore = ChosenLLM("close", {"ticket": "ORD_5555"})
    assert (await route(underscore, "Close ticket ORD_5555", [skill]))[0] is None
