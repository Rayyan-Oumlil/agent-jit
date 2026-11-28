import dataclasses
from typing import Any

import pytest

from agent_jit.compiler import compile_branched, load_skill, skill_is_current
from agent_jit.ir import Refusal, Trace
from agent_jit.runtime import ExecFailure
from agent_jit.tools import ToolSpec
from tests.conftest import make_trace
from tests.unit.test_compiler import FakeCtx


def refund_trace(order: str, amount: int, kind: str = "refund") -> Trace:
    return make_trace(
        f"Handle order {order}",
        ("get_order", {"order_id": order}, {"kind": kind, "amount": amount}, "read"),
        ("refund_order", {"order_id": order, "amount": amount}, {"status": "done"}, "write"),
        answer=f"Refunded {amount} for order {order}.",
        run_id=f"r{order}",
    )


def exchange_trace(
    order: str, amount: int, answer: str | None = None, size: str | None = None
) -> Trace:
    args: dict[str, Any] = {"order_id": order}
    request = f"Handle order {order}"
    if size is not None:
        args["size"] = size
        request += f" size {size}"
    return make_trace(
        request,
        ("get_order", {"order_id": order}, {"kind": "exchange", "amount": amount}, "read"),
        ("exchange_order", args, {"status": "done"}, "write"),
        answer=answer or f"Exchange started for order {order}.",
        run_id=f"x{order}",
    )


def groups() -> list[list[Trace]]:
    return [
        [refund_trace("8821", 125), refund_trace("7730", 340)],
        [exchange_trace("5512", 60), exchange_trace("6603", 80)],
    ]


def ctx_for(kind: str) -> FakeCtx:
    ctx = FakeCtx()
    ctx.results["get_order"] = {"kind": kind, "amount": 75}
    ctx.results["refund_order"] = {"status": "done"}
    ctx.results["exchange_order"] = {"status": "done"}
    return ctx


async def test_each_branch_runs_its_own_steps() -> None:
    skill = compile_branched(groups(), "handle")
    run = load_skill(skill)
    refund_ctx = ctx_for("refund")
    assert await run(refund_ctx, order_id="9001") == "Refunded 75 for order 9001."
    assert [c[0] for c in refund_ctx.calls] == ["get_order", "refund_order"]
    exchange_ctx = ctx_for("exchange")
    assert await run(exchange_ctx, order_id="9001") == "Exchange started for order 9001."
    assert [c[0] for c in exchange_ctx.calls] == ["get_order", "exchange_order"]
    assert skill.tools == ("get_order", "refund_order", "exchange_order")
    assert skill.has_template
    assert "GUARDS_P" in skill.source and "GUARDS_0" in skill.source and "GUARDS_1" in skill.source


async def test_unseen_discriminator_value_runs_no_branch_step_and_fails() -> None:
    run = load_skill(compile_branched(groups(), "handle"))
    ctx = ctx_for("gift")
    with pytest.raises(ExecFailure, match="unknown branch"):
        await run(ctx, order_id="9001")
    assert [c[0] for c in ctx.calls] == ["get_order"]


def test_branches_that_disagree_on_parameters_refuse() -> None:
    sized = [exchange_trace("5512", 60, size="large"), exchange_trace("6603", 80, size="small")]
    with pytest.raises(Refusal, match="parameters"):
        compile_branched([groups()[0], sized], "handle")


def test_group_below_min_support_refuses() -> None:
    with pytest.raises(Refusal, match="at least 2"):
        compile_branched([groups()[0], groups()[1][:1]], "handle")


def test_no_discriminator_refuses_as_ambiguous() -> None:
    same = [
        [refund_trace("8821", 125, "same"), refund_trace("7730", 340, "same")],
        [exchange_trace("5512", 60), exchange_trace("6603", 80)],
    ]
    same[1] = [
        dataclasses.replace(
            t,
            steps=(
                dataclasses.replace(t.steps[0], result={"kind": "same", "amount": 1}),
                t.steps[1],
            ),
        )
        for t in same[1]
    ]
    with pytest.raises(Refusal, match="ambiguous"):
        compile_branched(same, "handle")


def test_a_single_group_is_refused() -> None:
    with pytest.raises(Refusal):
        compile_branched([groups()[0]], "handle")


def test_untemplated_answer_in_one_branch_means_no_template() -> None:
    free = [exchange_trace("5512", 60, "ok, on it"), exchange_trace("6603", 80, "sure thing")]
    skill = compile_branched([groups()[0], free], "handle")
    assert not skill.has_template


async def test_tampered_branch_source_is_refused_at_load_time() -> None:
    skill = compile_branched(groups(), "handle")
    for tampered in (
        skill.source + "\nimport os\n",
        skill.source.replace("ctx.fail(", "__import__("),
        skill.source.replace("== 'refund'", "== __import__('os')"),
    ):
        with pytest.raises(ValueError, match="not allowed"):
            load_skill(dataclasses.replace(skill, source=tampered))


async def test_hostile_discriminator_value_stays_data() -> None:
    evil = "a'); import os #\nb"
    hostile = [refund_trace("8821", 125, evil), refund_trace("7730", 340, evil)]
    skill = compile_branched([hostile, groups()[1]], "handle")
    ctx = ctx_for(evil)
    assert await load_skill(skill)(ctx, order_id="9001") == "Refunded 75 for order 9001."
    assert [c[0] for c in ctx.calls] == ["get_order", "refund_order"]


def test_skill_records_hashes_for_every_tool_of_every_branch() -> None:
    specs = [
        ToolSpec(n, {}, "read" if n == "get_order" else "write")
        for n in ("get_order", "refund_order", "exchange_order")
    ]
    skill = compile_branched(groups(), "handle", specs=specs)
    assert set(skill.schema_hashes) == {"get_order", "refund_order", "exchange_order"}
    assert skill_is_current(skill, specs)
    assert not skill_is_current(skill, specs[:2])


def test_existing_refusals_still_apply_to_every_trace() -> None:
    bad = [refund_trace("8821", 125), dataclasses.replace(refund_trace("7730", 340), success=False)]
    with pytest.raises(Refusal, match="not a confirmed success"):
        compile_branched([bad, groups()[1]], "handle")


def _flag_trace(order: str, flag: bool, tool: str) -> Trace:
    return make_trace(
        f"Handle order {order}",
        ("get_order", {"order_id": order}, {"gift": flag}, "read"),
        (tool, {"order_id": order}, {"status": "done"}, "write"),
        answer=f"Done {order}.",
        run_id=f"{tool}{order}",
    )


async def test_boolean_discriminator_is_not_fooled_by_an_integer_one() -> None:
    skill = compile_branched(
        [
            [_flag_trace("8821", True, "gift_wrap"), _flag_trace("7730", True, "gift_wrap")],
            [_flag_trace("5512", False, "ship"), _flag_trace("6603", False, "ship")],
        ],
        "handle",
    )
    run = load_skill(skill)
    ctx = FakeCtx()
    ctx.results["get_order"] = {"gift": 1}
    with pytest.raises(ExecFailure, match="unknown branch"):
        await run(ctx, order_id="9001")
    assert [c[0] for c in ctx.calls] == ["get_order"]


def test_guard_shaped_parameter_names_are_reserved() -> None:
    def trace(order: str) -> Trace:
        return make_trace(f"go {order}", ("w", {"GUARDS_0": order}, {}, "write"), run_id=order)

    from agent_jit.compiler import compile_skill

    with pytest.raises(Refusal, match="reserved"):
        compile_skill([trace("8821"), trace("7730")], "go")


def _status_trace(order: str, kind: str, status: str, tool: str) -> Trace:
    return make_trace(
        f"Handle order {order}",
        ("get_order", {"order_id": order}, {"kind": kind, "status": status}, "read"),
        (tool, {"order_id": order}, {"ok": True}, "write"),
        answer=f"Done {order}.",
        run_id=f"{tool}{order}",
    )


async def test_a_groups_own_prefix_guards_still_stop_its_write() -> None:
    skill = compile_branched(
        [
            [
                _status_trace("8821", "refund", "delivered", "refund_order"),
                _status_trace("7730", "refund", "delivered", "refund_order"),
            ],
            [
                _status_trace("5512", "exchange", "shipped", "exchange_order"),
                _status_trace("6603", "exchange", "shipped", "exchange_order"),
            ],
        ],
        "handle",
    )
    from agent_jit.runtime import Context, GuardViolation
    from agent_jit.tools import ToolRegistry

    ran: list[str] = []
    registry = ToolRegistry()

    async def get_order(order_id: str) -> dict[str, str]:
        return {"kind": "refund", "status": "cancelled"}

    async def refund_order(order_id: str) -> dict[str, bool]:
        ran.append("refund_order")
        return {"ok": True}

    registry.register("get_order", get_order, {}, effect="read")
    registry.register("refund_order", refund_order, {}, effect="write")
    with pytest.raises(GuardViolation):
        await load_skill(skill)(Context(registry), order_id="9001")
    assert ran == []
