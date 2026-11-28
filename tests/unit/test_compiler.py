import dataclasses
from collections.abc import Mapping
from typing import Any

import pytest

from agent_jit.compiler import CompiledSkill, compile_skill, load_skill
from agent_jit.guards import Guard
from agent_jit.ir import Refusal, Trace
from agent_jit.provenance import Param, extract, get_transform
from agent_jit.runtime import ExecFailure
from tests.conftest import make_trace, refund_trace

EVIL = "'); __import__('os').system('echo pwned') #\n\"\"\""


class FakeCtx:
    """Duck-typed stand-in for the runtime context."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.results: dict[str, Any] = {
            "get_order": {"status": "delivered", "amount": 75},
            "refund_order": {"status": "refunded"},
        }

    async def call(
        self, index: int, tool: str, args: Mapping[str, Any], guards: tuple[Guard, ...]
    ) -> Any:
        self.calls.append((tool, dict(args)))
        return self.results.get(tool, {})

    def fail(self, message: str) -> None:
        raise ExecFailure(message)

    def get(self, result: Any, path: tuple[str | int, ...], transform: str) -> Any:
        return get_transform(transform)(extract(result, path))


@pytest.fixture
def fake_ctx() -> FakeCtx:
    return FakeCtx()


async def test_compiles_and_runs_with_new_input(
    two_refunds: list[Trace], fake_ctx: FakeCtx
) -> None:
    skill = compile_skill(two_refunds, "refund")
    answer = await load_skill(skill)(fake_ctx, order_id="9001")
    assert fake_ctx.calls[0] == ("get_order", {"order_id": "9001"})
    assert fake_ctx.calls[1] == ("refund_order", {"order_id": "9001", "amount": 75})
    assert answer == "Refunded 75 for order 9001."
    assert skill.has_template
    assert skill.params == (Param("order_id", "str"),)
    assert skill.tools == ("get_order", "refund_order")
    assert skill.example_request == "Refund order 8821"


def test_generated_source_is_readable_and_has_literal_guards(two_refunds: list[Trace]) -> None:
    source = compile_skill(two_refunds, "refund").source
    assert "GUARDS = (" in source
    assert "Guard(0, ('status',), 'equals', 'delivered')" in source
    assert "async def run(ctx, *, order_id):" in source
    assert "await ctx.call(0, 'get_order'" in source


async def test_non_identity_transform_is_applied_to_the_parameter(fake_ctx: FakeCtx) -> None:
    def trace(order: int) -> Trace:
        return make_trace(
            f"Refund order {order}",
            ("get_order", {"order_id": order}, {"status": "delivered"}, "read"),
            ("refund_order", {"order_id": order}, {"status": "refunded"}, "write"),
            answer=f"Refunded order {order}.",
        )

    skill = compile_skill([trace(8821), trace(7730)], "refund")
    answer = await load_skill(skill)(fake_ctx, order_id="9001")
    assert fake_ctx.calls[0] == ("get_order", {"order_id": 9001})
    assert answer == "Refunded order 9001."


async def test_hostile_strings_stay_data(fake_ctx: FakeCtx) -> None:
    traces = [
        refund_trace("8821", 125, "a", note=EVIL),
        refund_trace("7730", 340, "b", note=EVIL),
    ]
    skill = compile_skill(traces, "s")
    await load_skill(skill)(fake_ctx, order_id="9001")
    assert fake_ctx.calls[-1][1]["note"] == EVIL
    assert "pwned" not in [line.strip() for line in skill.source.splitlines()]


async def test_hostile_answer_text_and_argument_names_stay_data(fake_ctx: FakeCtx) -> None:
    key = "x'): import os #"

    def trace(order: str) -> Trace:
        return make_trace(
            f"Refund order {order}",
            ("get_order", {"order_id": order}, {"status": "delivered"}, "read"),
            ("refund_order", {"order_id": order, key: "v"}, {"status": "refunded"}, "write"),
            answer=f"Done {EVIL} for {order}",
        )

    skill = compile_skill([trace("8821"), trace("7730")], "s")
    answer = await load_skill(skill)(fake_ctx, order_id="9001")
    assert answer == f"Done {EVIL} for 9001"
    assert fake_ctx.calls[-1][1][key] == "v"


def test_tampered_source_is_refused_at_load_time(two_refunds: list[Trace]) -> None:
    skill = compile_skill(two_refunds, "refund")
    evil = dataclasses.replace(skill, source=skill.source + "\nimport os\n")
    with pytest.raises(ValueError, match="not allowed"):
        load_skill(evil)
    evil2 = dataclasses.replace(skill, source=skill.source.replace("ctx.get", "__import__"))
    with pytest.raises(ValueError, match="not allowed"):
        load_skill(evil2)


def _refusal_cases() -> dict[str, tuple[list[Trace], str, int]]:
    ok = [refund_trace("8821", 125, "a"), refund_trace("7730", 340, "b")]
    failed = [ok[0], dataclasses.replace(ok[1], success=False)]
    unchecked = [ok[0], dataclasses.replace(ok[1], success=None)]
    irreversible = [
        make_trace(f"wire {o}", ("wire", {"order_id": o}, {"s": "ok"}, "irreversible"), run_id=o)
        for o in ("8821", "7730")
    ]
    empty = [make_trace("hi", run_id="a"), make_trace("hi", run_id="b")]
    only_failed_read = [
        make_trace("hi", ("probe", {}, {"error": "x"}, "read", False), run_id="a"),
        make_trace("hi", ("probe", {}, {"error": "x"}, "read", False), run_id="b"),
    ]
    failed_write = [
        make_trace(
            f"Refund order {o}",
            ("refund_order", {"order_id": o}, {"error": "busy"}, "write", False),
            ("refund_order", {"order_id": o}, {"status": "ok"}, "write"),
            run_id=o,
        )
        for o in ("8821", "7730")
    ]
    differing = [
        make_trace("Refund order 8821", ("a", {}, {}, "write"), run_id="a"),
        make_trace("Refund order 7730", ("b", {}, {}, "write"), run_id="b"),
    ]
    tuple_const = [
        make_trace(f"Refund order {o}", ("w", {"t": (1, 2)}, {}, "write"), run_id=o)
        for o in ("8821", "7730")
    ]
    return {
        "one_trace": (ok[:1], "refund", 2),
        "failed_trace": (failed, "refund", 2),
        "unchecked_trace": (unchecked, "refund", 2),
        "irreversible": (irreversible, "refund", 2),
        "no_steps": (empty, "refund", 2),
        "only_failed_read": (only_failed_read, "refund", 2),
        "failed_write": (failed_write, "refund", 2),
        "differing_sequences": (differing, "refund", 2),
        "tuple_constant": (tuple_const, "refund", 2),
        "bad_name": (ok, "not an identifier", 2),
        "keyword_name": (ok, "class", 2),
        "min_support_three": (ok, "refund", 3),
    }


@pytest.mark.parametrize("case", list(_refusal_cases()))
def test_refusals(case: str) -> None:
    traces, name, min_support = _refusal_cases()[case]
    with pytest.raises(Refusal):
        compile_skill(traces, name, min_support=min_support)


def test_reserved_parameter_name_is_refused() -> None:
    def trace(o: str) -> Trace:
        return make_trace(f"go {o}", ("w", {"ctx": o}, {}, "write"), run_id=o)

    with pytest.raises(Refusal, match="reserved"):
        compile_skill([trace("8821"), trace("7730")], "s")


async def test_free_text_answer_has_no_template(fake_ctx: FakeCtx) -> None:
    traces = [
        refund_trace("8821", 125, "a"),
        dataclasses.replace(refund_trace("7730", 340, "b"), answer="All set, money is on its way"),
    ]
    skill = compile_skill(traces, "refund")
    assert not skill.has_template
    assert await load_skill(skill)(fake_ctx, order_id="9001") is None
    assert fake_ctx.calls[1][0] == "refund_order"


async def test_static_answer_is_a_literal(fake_ctx: FakeCtx) -> None:
    def trace(o: str) -> Trace:
        return make_trace(
            f"Refund order {o}",
            ("refund_order", {"order_id": o}, {"status": "refunded"}, "write"),
            answer="Done.",
            run_id=o,
        )

    skill = compile_skill([trace("8821"), trace("7730")], "s")
    assert skill.has_template
    assert await load_skill(skill)(fake_ctx, order_id="9001") == "Done."


def test_compiled_skill_is_frozen(two_refunds: list[Trace]) -> None:
    skill: CompiledSkill = compile_skill(two_refunds, "refund")
    with pytest.raises(dataclasses.FrozenInstanceError):
        skill.name = "x"  # type: ignore[misc]
