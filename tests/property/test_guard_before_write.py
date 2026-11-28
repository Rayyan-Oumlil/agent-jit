import asyncio
from typing import Any

from hypothesis import given, settings
from hypothesis import strategies as st

from agent_jit.compiler import compile_skill
from agent_jit.guards import check
from agent_jit.runtime import execute
from agent_jit.tools import ToolRegistry
from tests.conftest import refund_trace

SKILL = compile_skill([refund_trace("8821", 125, "a"), refund_trace("7730", 340, "b")], "refund")
JSON_SCALARS = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(-1000, 1000),
    st.floats(allow_nan=False),
    st.text(max_size=8),
)
ORDERS = st.one_of(
    JSON_SCALARS,
    st.lists(JSON_SCALARS, max_size=2),
    st.dictionaries(st.sampled_from(["status", "amount", "extra"]), JSON_SCALARS, max_size=3),
)


async def run_once(order: Any) -> tuple[bool, int, int]:
    refunds = 0
    reg = ToolRegistry()

    async def get_order(order_id: str) -> Any:
        return order

    async def refund_order(order_id: str, amount: Any) -> dict[str, str]:
        nonlocal refunds
        refunds += 1
        return {"status": "refunded"}

    reg.register("get_order", get_order, {}, effect="read")
    reg.register("refund_order", refund_order, {}, effect="write")
    result = await execute(SKILL, {"order_id": "9001"}, reg)
    # the compiled source keeps GUARDS as literals; recompute them from the skill's own module
    ns: dict[str, Any] = {}
    exec(compile(SKILL.source, "<skill>", "exec"), ns)
    step0_ok = all(check(g, order) for g in ns["GUARDS"] if g.step == 0)
    return step0_ok, refunds, len(result.steps)


@settings(max_examples=200, deadline=None)
@given(order=ORDERS)
def test_a_mutating_tool_never_runs_after_a_failed_guard(order: Any) -> None:
    step0_ok, refunds, steps = asyncio.run(run_once(order))
    if step0_ok:
        assert refunds <= 1
    else:
        assert refunds == 0
        assert steps == 1
