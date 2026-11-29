"""Values taken from a list item past the first: bound, guarded, and refused when ambiguous."""

from collections.abc import Mapping
from typing import Any

import pytest

from agent_jit.compiler import compile_skill, load_skill
from agent_jit.ir import Effect, Refusal, Trace
from agent_jit.provenance import FromStep, bind_arguments
from agent_jit.runtime import Context, ExecFailure, GuardViolation
from agent_jit.tools import ToolRegistry
from tests.conftest import make_trace

APPS = ("mail", "bank", "chat")


def lookup_trace(n: int) -> Trace:
    accounts = [{"app": app, "token": f"{app[0]}{n}"} for app in APPS]
    return make_trace(
        "Check my bank balance",
        ("list_accounts", {}, accounts, "read"),
        ("login", {"token": f"b{n}"}, {"session": f"s{n}"}, "read"),
        ("get_balance", {"session": f"s{n}"}, {"amount": 10 * n}, "read"),
        answer=f"Balance {10 * n}.",
        run_id=f"r{n}",
    )


def registry(order: tuple[str, ...], logins: list[str]) -> ToolRegistry:
    tools = ToolRegistry()

    async def list_accounts() -> list[dict[str, str]]:
        return [{"app": app, "token": f"{app[0]}9"} for app in order]

    async def login(token: str) -> Mapping[str, str]:
        logins.append(token)
        return {"session": f"s-{token}"}

    async def get_balance(session: str) -> Mapping[str, int]:
        return {"amount": 99}

    tools.register("list_accounts", list_accounts, {}, effect="read")
    tools.register("login", login, {}, effect="read")
    tools.register("get_balance", get_balance, {}, effect="read")
    return tools


async def test_a_value_from_a_later_list_item_compiles_and_runs() -> None:
    skill = compile_skill([lookup_trace(1), lookup_trace(2)], "balance")
    logins: list[str] = []
    answer = await load_skill(skill)(Context(registry(APPS, logins)))
    assert answer == "Balance 99."
    assert logins == ["b9"]


@pytest.mark.parametrize("order", [("mail", "chat", "bank"), ("bank", "mail", "chat")])
async def test_a_reordered_list_fails_a_guard_before_the_wrong_item_is_used(
    order: tuple[str, ...],
) -> None:
    skill = compile_skill([lookup_trace(1), lookup_trace(2)], "balance")
    logins: list[str] = []
    with pytest.raises((ExecFailure, GuardViolation)):
        await load_skill(skill)(Context(registry(order, logins)))
    assert logins == []


async def test_a_list_that_is_too_short_fails_cleanly() -> None:
    skill = compile_skill([lookup_trace(1), lookup_trace(2)], "balance")
    with pytest.raises((ExecFailure, GuardViolation)):
        await load_skill(skill)(Context(registry(("mail",), [])))


def dup_trace(n: int, effect: Effect, first: str | None = None) -> Trace:
    items: list[dict[str, Any]] = [{"id": first or f"x{n}"}, {"id": "other"}, {"id": f"x{n}"}]
    return make_trace(
        "Do the thing",
        ("list_items", {}, items, "read"),
        ("act", {"key": f"x{n}"}, {"ok": True}, effect),
        answer="Done.",
        run_id=f"d{n}",
    )


def test_index_zero_wins_when_it_and_a_later_item_both_match_a_read() -> None:
    bound = bind_arguments([dup_trace(1, "read"), dup_trace(2, "read")])
    assert bound[1].args["key"] == FromStep(0, (0, "id"), "identity")


def test_a_write_argument_is_never_bound_to_a_later_list_item() -> None:
    def trace(n: int) -> Trace:
        return make_trace(
            "Do the thing",
            ("list_items", {}, [{"id": "other"}, {"id": f"x{n}"}], "read"),
            ("act", {"key": f"x{n}"}, {"ok": True}, "write"),
            answer="Done.",
            run_id=f"w{n}",
        )

    with pytest.raises(Refusal, match=r"act\.key"):
        compile_skill([trace(1), trace(2)], "act")


def test_a_write_still_binds_to_index_zero_when_a_later_item_matches_too() -> None:
    bound = bind_arguments([dup_trace(1, "write"), dup_trace(2, "write")])
    assert bound[1].args["key"] == FromStep(0, (0, "id"), "identity")
