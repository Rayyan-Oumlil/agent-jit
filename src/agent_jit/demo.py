"""A toy refund agent run five times, with a mock LLM and no API key.

    python -m agent_jit.demo

Runs 1 and 2 are recorded, then compiled. Run 3 uses zero inner LLM calls. In run 4 a guard fails
*after* the refund ran and the agent asks to refund again; the journal answers without running
it. In run 5 a guard fails before any write. Nothing here measures anything: the "LLM" is a
deterministic script, so token counts are fixed numbers, not results.
"""

from __future__ import annotations

import asyncio
import json
import re
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent_jit.core import AgentJIT, RunResult
from agent_jit.ir import Message, Reply, ToolCallReq, ToolRejected, Trace
from agent_jit.stats import RunStats
from agent_jit.tools import LLMClient, ToolCaller, ToolRegistry, ToolSpec

ORDERS: dict[str, tuple[str, int, str]] = {
    "8821": ("delivered", 125, "CUS-101"),
    "7730": ("delivered", 340, "CUS-102"),
    "9001": ("delivered", 275, "CUS-103"),
    "9002": ("delivered", 410, "CUS-104"),
    "9003": ("cancelled", 90, "CUS-105"),
}
CUSTOMERS: dict[str, tuple[str, str]] = {
    "CUS-101": ("Ada", "ada@example.com"),
    "CUS-102": ("Grace", "grace@example.com"),
    "CUS-103": ("Alan", "alan@example.com"),
    "CUS-104": ("Edsger", "edsger@example.com"),
    "CUS-105": ("Barbara", "barbara@example.com"),
}
ORDER_OF_EMAIL = {
    email: next(o for o, v in ORDERS.items() if CUSTOMERS[v[2]][1] == email)
    for _, email in CUSTOMERS.values()
}
RUNS = ("8821", "7730", "9001", "9002", "9003")
ROUTER_TOKENS = 20
AGENT_TOKENS = 50


class Shop:
    """Five tools over a tiny in-memory shop. Counters record what really executed."""

    def __init__(self) -> None:
        self.refunds: Counter[str] = Counter()
        self.emails: Counter[str] = Counter()
        self.registry = ToolRegistry()
        schema: dict[str, Any] = {"type": "object"}

        async def get_order(order_id: str) -> dict[str, Any]:
            if order_id not in ORDERS:
                raise ToolRejected(f"unknown order {order_id}")
            status, amount, customer = ORDERS[order_id]
            return {"status": status, "amount": amount, "customer_id": customer}

        async def get_customer(customer_id: str) -> dict[str, str]:
            name, email = CUSTOMERS[customer_id]
            return {"name": name, "email": email}

        async def search_orders(customer_id: str) -> dict[str, list[str]]:
            # other open orders of the customer; nobody in the demo has any
            return {"open_orders": []}

        async def refund_order(order_id: str, amount: int) -> dict[str, str]:
            self.refunds[order_id] += 1
            return {"status": "pending_review" if order_id == "9002" else "refunded"}

        async def send_email(to: str, subject: str) -> dict[str, bool]:
            self.emails[ORDER_OF_EMAIL[to]] += 1
            return {"queued": True}

        self.registry.register("get_order", get_order, schema, effect="read")
        self.registry.register("get_customer", get_customer, schema, effect="read")
        self.registry.register("search_orders", search_orders, schema, effect="read")
        self.registry.register("refund_order", refund_order, schema, effect="write")
        self.registry.register("send_email", send_email, schema, effect="write")

    def writes(self) -> int:
        return sum(self.refunds.values()) + sum(self.emails.values())


class MockLLM:
    """A deterministic policy over the message history: routes, plans, answers. No network."""

    def __init__(self) -> None:
        self.repeat_refund_requests = 0

    async def complete(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> Reply:
        if messages[0].content.startswith("You route"):
            return self._route(messages[0].content)
        return self._agent(messages)

    @staticmethod
    def _route(prompt: str) -> Reply:
        request = prompt.rsplit("Request: ", 1)[1]
        match = re.search(r"Refund order (\d{4})", request)
        body: dict[str, Any] = {"skill": None, "params": {}}
        if match and "skill_1" in prompt:
            body = {"skill": "skill_1", "params": {"order_id": match.group(1)}}
        return Reply(json.dumps(body), tokens=ROUTER_TOKENS)

    def _agent(self, messages: Sequence[Message]) -> Reply:
        found = re.search(r"(\d{4})", messages[0].content)
        assert found is not None, "the demo requests always name a four digit order"
        order_id = found.group(1)
        done = _calls_so_far(messages)
        names = [name for name, _ in done]
        results = dict(done)  # the latest result per tool
        if "get_order" not in names:
            return self._call(messages, "get_order", {"order_id": order_id})
        order = results["get_order"]
        if order["status"] != "delivered":
            return self._final(f"Order {order_id} cannot be refunded ({order['status']}).")
        if "get_customer" not in names:
            return self._call(messages, "get_customer", {"customer_id": order["customer_id"]})
        if "refund_order" not in names:
            args = {"order_id": order_id, "amount": order["amount"]}
            return self._call(messages, "refund_order", args)
        if results["refund_order"]["status"] == "pending_review":
            if names.count("refund_order") == 1:
                self.repeat_refund_requests += 1
                args = {"order_id": order_id, "amount": order["amount"]}
                return self._call(messages, "refund_order", args)
            return self._final(f"Refund for order {order_id} is pending review.")
        email = results["get_customer"]["email"]
        if "send_email" not in names:
            return self._call(messages, "send_email", {"to": email, "subject": "Your refund"})
        if "search_orders" not in names:
            return self._call(messages, "search_orders", {"customer_id": order["customer_id"]})
        return self._final(f"Refunded {order['amount']} for order {order_id} and emailed {email}.")

    @staticmethod
    def _call(messages: Sequence[Message], name: str, args: dict[str, Any]) -> Reply:
        call = ToolCallReq(f"call_{len(messages)}", name, args)
        return Reply("", tool_calls=(call,), tokens=AGENT_TOKENS)

    @staticmethod
    def _final(text: str) -> Reply:
        return Reply(text, tokens=AGENT_TOKENS)


def _calls_so_far(messages: Sequence[Message]) -> list[tuple[str, dict[str, Any]]]:
    """(tool name, parsed result) for every tool call already answered, in order."""
    names = {c.id: c.name for m in messages for c in m.tool_calls}
    return [
        (names[m.tool_call_id or ""], json.loads(m.content)) for m in messages if m.role == "tool"
    ]


async def shop_agent(
    request: str, llm: LLMClient, tools: ToolCaller, history: Sequence[Message]
) -> str:
    """A plain tool-calling loop. With a non-empty ``history`` it continues that conversation."""
    messages = list(history) or [Message("user", request)]
    for _ in range(12):
        reply = await llm.complete(messages, tools.specs())
        if not reply.tool_calls:
            return reply.content
        messages.append(Message("assistant", reply.content, tool_calls=reply.tool_calls))
        for call in reply.tool_calls:
            try:
                result: Any = await tools.call(call.name, call.args)
            except ToolRejected as exc:
                result = {"error": str(exc)}
            messages.append(Message("tool", json.dumps(result), tool_call_id=call.id))
    raise RuntimeError("the agent did not finish within 12 steps")


@dataclass(frozen=True)
class DemoReport:
    results: tuple[RunResult, ...]
    refunds: Mapping[str, int]
    emails: Mapping[str, int]
    writes_per_run: tuple[int, ...] = ()
    repeat_refund_requests: int = 0
    stats: RunStats | None = None


def _refunded(trace: Trace) -> bool:
    return trace.answer.startswith("Refunded")


async def run_demo(workdir: Path) -> DemoReport:
    shop, llm = Shop(), MockLLM()
    jit = AgentJIT(workdir / "demo.sqlite", min_support=2, skills_dir=workdir / "skills")
    wrapped = jit.wrap(shop_agent, llm, shop.registry, success_check=_refunded)
    results: list[RunResult] = []
    writes: list[int] = []
    for order_id in RUNS:
        before = shop.writes()
        results.append(await wrapped.run(f"Refund order {order_id}"))
        writes.append(shop.writes() - before)
    return DemoReport(
        tuple(results),
        dict(shop.refunds),
        dict(shop.emails),
        tuple(writes),
        llm.repeat_refund_requests,
        wrapped.stats,
    )


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        workdir = Path(tmp)
        report = asyncio.run(run_demo(workdir))
        source = (workdir / "skills" / "skill_1.py").read_text()
    print("agent-jit toy demo: mock LLM, no API key, nothing measured\n")
    for n, (order_id, result, writes) in enumerate(
        zip(RUNS, report.results, report.writes_per_run, strict=True), start=1
    ):
        print(
            f"run {n} {result.path:<9} inner_llm_calls={result.inner_llm_calls} "
            f"router_tokens={result.router_tokens} writes_performed={writes}  "
            f"Refund order {order_id} -> {result.answer}"
        )
    print(f"\nrefunds executed per order: {dict(report.refunds)}")
    print(f"emails sent per order:      {dict(report.emails)}")
    print(
        f"the agent asked to refund 9002 again {report.repeat_refund_requests} time(s); "
        "the journal answered it without executing"
    )
    print("\ngenerated skill_1.py:\n")
    print(source)


if __name__ == "__main__":
    main()
