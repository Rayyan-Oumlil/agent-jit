from collections.abc import Sequence

import pytest

from agent_jit.compiler import CompiledSkill, compile_skill
from agent_jit.ir import Message, Reply, Trace
from agent_jit.router import Route, route
from agent_jit.tools import ToolSpec
from tests.conftest import make_trace


class FixedLLM:
    def __init__(self, content: str, tokens: int = 20) -> None:
        self.content = content
        self.tokens = tokens
        self.seen: list[Sequence[Message]] = []

    async def complete(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> Reply:
        self.seen.append(messages)
        assert not tools
        return Reply(self.content, tokens=self.tokens)


@pytest.fixture
def skill(two_refunds: list[Trace]) -> CompiledSkill:
    return compile_skill(two_refunds, "refund")


def _status_skill() -> CompiledSkill:
    def trace(word: str, shown: str) -> Trace:
        return make_trace(
            f"set status {shown} now",
            ("set_status", {"s": word}, {"ok": True}, "write"),
            answer="Done.",
            run_id=word,
        )

    return compile_skill([trace("shipped", "Shipped"), trace("pending", "Pending")], "status")


def _int_skill() -> CompiledSkill:
    def trace(order: int) -> Trace:
        return make_trace(
            f"Refund order {order}",
            ("refund_order", {"order_id": order}, {"status": "ok"}, "write"),
            answer="Done.",
            run_id=str(order),
        )

    return compile_skill([trace(8821), trace(7730)], "refund_int")


async def test_valid_route(skill: CompiledSkill) -> None:
    llm = FixedLLM('{"skill": "refund", "params": {"order_id": "8821"}}')
    assert await route(llm, "Refund order 8821", [skill]) == (
        Route(skill, {"order_id": "8821"}),
        20,
    )


async def test_prompt_lists_skills_and_the_request(skill: CompiledSkill) -> None:
    llm = FixedLLM("{}")
    await route(llm, "Refund order 8821", [skill])
    prompt = llm.seen[0][0].content
    assert "refund" in prompt and "Refund order 8821" in prompt and "order_id" in prompt


async def test_invented_parameter_is_rejected(skill: CompiledSkill) -> None:
    llm = FixedLLM('{"skill": "refund", "params": {"order_id": "1234"}}', tokens=20)
    assert await route(llm, "refund order 8821", [skill]) == (None, 20)


@pytest.mark.parametrize(
    "content",
    [
        "nonsense",
        "[]",
        "null",
        '{"skill": "x", "params": {}}',
        '{"skill": "refund", "params": {}}',
        '{"skill": "refund"}',
        '{"skill": "refund", "params": []}',
        '{"skill": "refund", "params": {"order_id": "8821", "extra": "8821"}}',
        '{"skill": "refund", "params": {"order_id": 8821}}',
        '{"skill": "refund", "params": {"order_id": "821"}}',
        '{"skill": null, "params": {}}',
        '{"skill": 3, "params": {}}',
    ],
)
async def test_bad_replies_give_no_route(skill: CompiledSkill, content: str) -> None:
    assert await route(FixedLLM(content, tokens=7), "refund order 8821", [skill]) == (None, 7)


async def test_value_glued_to_other_letters_is_not_in_the_request(skill: CompiledSkill) -> None:
    llm = FixedLLM('{"skill": "refund", "params": {"order_id": "8821"}}')
    assert (await route(llm, "refund order x8821y", [skill]))[0] is None


async def test_no_skills_means_no_llm_call() -> None:
    llm = FixedLLM("{}")
    assert await route(llm, "anything", []) == (None, 0)
    assert llm.seen == []


async def test_integer_parameters_are_normalized() -> None:
    skill = _int_skill()
    for reply in ('{"order_id": "9001"}', '{"order_id": 9001}'):
        llm = FixedLLM('{"skill": "refund_int", "params": ' + reply + "}")
        found, _ = await route(llm, "Refund order 9001", [skill])
        assert found == Route(skill, {"order_id": 9001})


@pytest.mark.parametrize("value", ['"90x1"', "true", "9001.5", "null", '["9001"]'])
async def test_malformed_integer_parameters_are_rejected(value: str) -> None:
    llm = FixedLLM('{"skill": "refund_int", "params": {"order_id": ' + value + "}}")
    assert (await route(llm, "Refund order 9001", [_int_skill()]))[0] is None


async def test_case_changed_parameter_is_matched_ignoring_case() -> None:
    skill = _status_skill()
    llm = FixedLLM('{"skill": "status", "params": {"s": "Delivered"}}')
    found, _ = await route(llm, "set status Delivered now", [skill])
    assert found == Route(skill, {"s": "Delivered"})


async def test_picks_the_named_skill_among_several(skill: CompiledSkill) -> None:
    other = _status_skill()
    llm = FixedLLM('{"skill": "status", "params": {"s": "Shipped"}}')
    found, _ = await route(llm, "set status Shipped now", [skill, other])
    assert found is not None and found.skill.name == "status"


async def test_skill_without_parameters_routes_with_empty_params() -> None:
    def trace(i: str) -> Trace:
        return make_trace(
            "Restart maintenance",
            ("restart", {"job": "nightly"}, {"ok": True}, "write"),
            answer="Done.",
            run_id=i,
        )

    skill = compile_skill([trace("a"), trace("b")], "restart")
    llm = FixedLLM('{"skill": "restart", "params": {}}')
    assert (await route(llm, "Restart maintenance", [skill]))[0] == Route(skill, {})


@pytest.mark.parametrize(
    "request_text",
    [
        "Refund order -9001",
        "Refund order +9001",
        "Refund order 9001.50",
        "Refund order 9001,50",
        "Refund order 1.9001",
        "Refund order 1,9001",
    ],
)
async def test_digits_that_are_part_of_a_bigger_number_are_not_a_match(
    skill: CompiledSkill, request_text: str
) -> None:
    llm = FixedLLM('{"skill": "refund", "params": {"order_id": "9001"}}')
    assert (await route(llm, request_text, [skill]))[0] is None


@pytest.mark.parametrize(
    ("request_text", "learned"),
    [
        ("Refund order 9001.", "Refund order {}"),
        ("Refund order 9001, please", "Refund order {}, please"),
        ("(9001)", "({})"),
    ],
)
async def test_digits_followed_by_sentence_punctuation_still_match(
    request_text: str, learned: str
) -> None:
    def trace(order: str) -> Trace:
        return make_trace(
            learned.format(order),
            ("get_order", {"order_id": order}, {"amount": int(order[:2])}, "read"),
            answer=f"Order {order} is {int(order[:2])}.",
            run_id=order,
        )

    # A read-only skill learned from the same wording, so the parameter matching is under test.
    show = compile_skill([trace("8821"), trace("7730")], "refund")
    llm = FixedLLM('{"skill": "refund", "params": {"order_id": "9001"}}')
    assert (await route(llm, request_text, [show]))[0] == Route(show, {"order_id": "9001"})


async def test_float_strings_must_be_plain_decimals() -> None:
    def trace(amount: float, shown: str) -> Trace:
        return make_trace(
            f"pay {shown} now",
            ("pay", {"amount": amount}, {"ok": True}, "write"),
            answer="Done.",
            run_id=shown,
        )

    skill = compile_skill([trace(12.5, "12.5"), trace(7.25, "7.25")], "pay")
    assert skill.params[0].kind == "float"
    ok = FixedLLM('{"skill": "pay", "params": {"amount": "30.5"}}')
    assert (await route(ok, "pay 30.5 now", [skill]))[0] == Route(skill, {"amount": 30.5})
    for bad in ('"3_0.5"', '"3e1"', '"30.5 "', '"inf"'):
        llm = FixedLLM('{"skill": "pay", "params": {"amount": ' + bad + "}}")
        assert (await route(llm, "pay 3_0.5 3e1 30.5 inf now", [skill]))[0] is None
