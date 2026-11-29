"""Properties of the newest safety rules: the request-shape gate and positional list bindings."""

import asyncio
import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from agent_jit.compiler import CompiledSkill, compile_skill, load_skill
from agent_jit.ir import Message, Reply
from agent_jit.router import route
from agent_jit.runtime import Context, ExecFailure, GuardViolation
from agent_jit.tools import ToolRegistry, ToolSpec
from tests.conftest import make_trace


def refund(order: str) -> Any:
    return make_trace(
        f"Refund order {order}.",
        ("get_order", {"order_id": order}, {"amount": 5}, "read"),
        ("refund_order", {"order_id": order, "amount": 5}, {"status": "ok"}, "write"),
        answer=f"Refunded order {order}.",
        run_id=order,
    )


class ChosenLLM:
    def __init__(self, order: str) -> None:
        self.body = json.dumps({"skill": "refund", "params": {"order_id": order}})

    async def complete(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> Reply:
        return Reply(self.body, tokens=1)


def normalise(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", text.casefold()).split())


WORDS = st.sampled_from(
    ["please", "now", "cancel", "refund", "order", "the", "my", "do", "not", "show", "urgent"]
)
FILLER = st.lists(WORDS, max_size=3).map(" ".join)
ORDER_ID = st.from_regex(r"[0-9]{4}", fullmatch=True)
JOIN = st.sampled_from([" ", "  ", ", ", ". ", ": "])


@settings(max_examples=300, deadline=None)
@given(before=FILLER, middle=FILLER, after=FILLER, order=ORDER_ID, sep=JOIN)
def test_a_writing_skill_runs_only_for_a_request_that_reads_as_the_learned_one(
    before: str, middle: str, after: str, order: str, sep: str
) -> None:
    skill = compile_skill([refund("8821"), refund("7730")], "refund")
    request = f"{before}{sep}Refund {middle} order {order}{sep}{after}".strip()
    routed, _ = asyncio.run(route(ChosenLLM(order), request, [skill]))
    if routed is not None:
        # An oracle independent of the implementation: nothing but the learned words and the id.
        assert normalise(request) == f"refund order {order}"


async def run_skill(skill: CompiledSkill, tools: ToolRegistry) -> Any:
    return await load_skill(skill)(Context(tools))


APPS = ("mail", "bank", "chat")


def lookup_trace(n: int) -> Any:
    accounts = [{"app": app, "token": f"{app[0]}{n}"} for app in APPS]
    return make_trace(
        "Pay from my bank account",
        ("list_accounts", {}, accounts, "read"),
        ("login", {"token": f"b{n}"}, {"session": f"s{n}"}, "read"),
        ("pay", {"session": f"s{n}"}, {"ok": True}, "write"),
        answer="Paid.",
        run_id=f"r{n}",
    )


@settings(max_examples=200, deadline=None)
@given(
    accounts=st.lists(
        st.tuples(
            st.sampled_from(["mail", "bank", "chat", "x"]),
            st.text("abc123", min_size=1, max_size=3),
        ),
        max_size=5,
    )
)
def test_a_reordered_or_changed_list_never_makes_a_write_use_the_wrong_account(
    accounts: list[tuple[str, str]],
) -> None:
    skill = compile_skill([lookup_trace(1), lookup_trace(2)], "pay")
    logins: list[str] = []
    paid: list[str] = []

    async def list_accounts() -> list[dict[str, str]]:
        return [{"app": app, "token": token} for app, token in accounts]

    async def login(token: str) -> Mapping[str, str]:
        logins.append(token)
        return {"session": f"s-{token}"}

    async def pay(session: str) -> Mapping[str, bool]:
        paid.append(session)
        return {"ok": True}

    tools = ToolRegistry()
    tools.register("list_accounts", list_accounts, {}, effect="read")
    tools.register("login", login, {}, effect="read")
    tools.register("pay", pay, {}, effect="write")
    try:
        asyncio.run(run_skill(skill, tools))
    except (ExecFailure, GuardViolation):
        pass
    except Exception as exc:  # any other failure is also a test failure
        pytest.fail(f"unexpected {type(exc).__name__}: {exc}")
    # Position 1 must hold the bank account for anything to run; then its own token is used.
    for token in logins:
        assert len(accounts) > 1 and accounts[1][0] == "bank" and token == accounts[1][1]
    for session in paid:
        assert session in {f"s-{t}" for _, t in accounts if _ == "bank"}
