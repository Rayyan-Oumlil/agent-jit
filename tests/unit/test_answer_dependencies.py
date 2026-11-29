"""A skill keeps the data its answer depends on, and hands over when the model needs more."""

import re
from collections.abc import Sequence
from pathlib import Path

from agent_jit.compiler import compile_skill
from agent_jit.ir import Message, Reply, ToolCallReq, Trace
from agent_jit.tools import ToolSpec
from tests.conftest import make_trace
from tests.toy_agent import ScriptedLLM, ToyEnv
from tests.unit.test_core import build, refunded


def count_trace(name: str, n: int) -> Trace:
    orders = [{"order_id": str(1000 + i)} for i in range(n)]
    return make_trace(
        f"How many orders has {name} placed?",
        ("find_customer", {"name": name}, {"customer_id": f"C{n}", "name": name}, "read"),
        ("list_orders", {"customer_id": f"C{n}"}, {"orders": orders}, "read"),
        answer=f"{name} has placed {n} orders.",
        run_id=name,
    )


def test_a_read_the_untemplated_answer_depends_on_is_kept() -> None:
    skill = compile_skill([count_trace("Dara", 3), count_trace("Hana", 5)], "count")
    assert skill.tools == ("find_customer", "list_orders")
    assert not skill.has_template


def test_a_dead_read_is_still_dropped_when_the_answer_is_fully_templated() -> None:
    def trace(order: str, amount: int) -> Trace:
        return make_trace(
            f"Show order {order}",
            ("get_order", {"order_id": order}, {"amount": amount}, "read"),
            ("audit_log", {}, {"rows": amount * 2}, "read"),
            answer=f"Order {order} is {amount}.",
            run_id=order,
        )

    skill = compile_skill([trace("8821", 125), trace("7730", 340)], "show")
    assert skill.tools == ("get_order",)
    assert skill.has_template


class NeedsMoreTools(ScriptedLLM):
    """When asked only to phrase an answer, it asks for one more tool call first."""

    def __init__(self) -> None:
        super().__init__(varied_answers=True)
        self.asked = False

    async def complete(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> Reply:
        phrasing = (
            not tools and len(messages) > 1 and not messages[0].content.startswith("You route")
        )
        if phrasing and not self.asked:
            self.asked = True
            order = re.search(r"(\d{4})", messages[0].content)
            assert order is not None
            call = ToolCallReq("more", "get_order", {"order_id": order.group(1)})
            return Reply("", (call,), tokens=7)
        return await super().complete(messages, tools)


async def test_a_phrasing_reply_that_wants_tools_hands_over_to_the_agent(tmp_path: Path) -> None:
    env, llm = ToyEnv(), NeedsMoreTools()
    wrapped = build(
        tmp_path, env, llm, check=lambda trace: refunded(trace) or "Done" in trace.answer
    )
    await wrapped.run("Refund order 8821")
    await wrapped.run("Refund order 7730")
    third = await wrapped.run("Refund order 9001")
    assert llm.asked
    assert third.path == "fallback"
    assert third.answer.startswith("Done")
    assert third.phrasing_tokens == 7
    assert env.refunds["9001"] == 1  # the skill's write was not repeated by the agent
