"""Findings of the milestone-3 review: write safety of branched skills and list-item bindings."""

import json

import pytest

from agent_jit.compiler import CompiledSkill, compile_branched, compile_skill
from agent_jit.ir import Message, Refusal, Reply, Trace
from agent_jit.router import route
from tests.conftest import make_trace


def flow(order: str, status: str, tool: str, verb: str) -> Trace:
    return make_trace(
        f"{verb} order {order}",
        ("get_order", {"order_id": order}, {"status": status}, "read"),
        (tool, {"order_id": order}, {"ok": True}, "write"),
        answer=f"Done {order}.",
        run_id=verb + order,
    )


def refund_group() -> list[Trace]:
    return [
        flow("8821", "delivered", "refund_order", "Refund"),
        flow("7730", "delivered", "refund_order", "Refund"),
    ]


def cancel_group(verb: str = "Cancel") -> list[Trace]:
    return [
        flow("5512", "processing", "cancel_order", verb),
        flow("6603", "processing", "cancel_order", verb),
    ]


def test_a_branch_chosen_by_data_is_refused_when_the_wording_names_the_branch() -> None:
    # "Cancel order N" with a delivered order would run refund_order: the data, not the request,
    # picks the branch, so a writing branch may not be learned from differently worded requests.
    with pytest.raises(Refusal, match="wording"):
        compile_branched([refund_group(), cancel_group()], "orders")


def test_a_branch_chosen_by_data_compiles_when_every_group_is_worded_alike() -> None:
    skill = compile_branched(
        [
            [
                flow("8821", "delivered", "refund_order", "Process"),
                flow("7730", "delivered", "refund_order", "Process"),
            ],
            cancel_group("Process"),
        ],
        "orders",
    )
    assert skill.request_shapes == ("process order {order_id}",)


def pay_trace(n: int, identifying_name: str) -> Trace:
    contacts = [
        {"name": identifying_name, "id": f"c{n}a"},
        {"name": f"{identifying_name} {n}", "id": f"c{n}b"},
    ]
    return make_trace(
        "Pay my landlord 50",
        ("list_contacts", {}, contacts, "read"),
        ("get_contact", {"id": f"c{n}b"}, {"iban": f"IBAN{n}"}, "read"),
        ("pay", {"iban": f"IBAN{n}", "amount": "50"}, {"ok": True}, "write"),
        answer="Paid.",
        run_id=f"p{n}",
    )


def test_a_later_list_item_with_no_stable_identity_is_not_compiled() -> None:
    # No field of the second contact is the same in every trace, so a reordered list would pay
    # the wrong person: nothing identifies the item.
    with pytest.raises(Refusal, match="identif"):
        compile_skill([pay_trace(1, "a1"), pay_trace(2, "a2")], "pay")


def test_a_skill_built_without_flags_is_treated_as_writing() -> None:
    bare = CompiledSkill("s", (), "", (), False, "x")
    assert bare.has_writes is True


class FixedLLM:
    def __init__(self, body: dict[str, object]) -> None:
        self.body = json.dumps(body)

    async def complete(self, messages: list[Message], tools: object) -> Reply:
        return Reply(self.body, tokens=1)


async def test_a_read_only_skill_is_not_run_for_a_request_that_asks_for_a_change() -> None:
    reads = [
        make_trace(
            f"Show order {o}",
            ("get_order", {"order_id": o}, {"status": "ok"}, "read"),
            answer="ok",
            run_id=o,
        )
        for o in ("1001", "2002")
    ]
    skill = compile_skill(reads, "show")
    llm = FixedLLM({"skill": "show", "params": {"order_id": "9001"}})
    routed, _ = await route(llm, "Cancel order 9001", [skill])  # type: ignore[arg-type]
    assert routed is None
    routed, _ = await route(llm, "Show order 9001", [skill])  # type: ignore[arg-type]
    assert routed is not None
