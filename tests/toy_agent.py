"""A scripted refund agent and mock LLM for facade tests. No network, no API key."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Sequence
from typing import Any

from agent_jit.ir import Effect, Message, Reply, ToolCallReq, ToolRejected
from agent_jit.tools import LLMClient, ToolCaller, ToolRegistry, ToolSpec

AMOUNTS = {"8821": 125, "7730": 340, "9001": 275, "9002": 410, "9003": 90}
ROUTE_TOKENS = 20
AGENT_TOKENS = 50


class ToyEnv:
    """get_order (read) and refund_order (write) over a few orders, with counters."""

    def __init__(self, refund_effect: Effect = "write") -> None:
        self.statuses: dict[str, str] = {}
        self.refund_status: dict[str, str] = {}
        self.executed: Counter[str] = Counter()
        self.refunds: Counter[str] = Counter()
        self.registry = ToolRegistry()

        async def get_order(order_id: str) -> dict[str, Any]:
            self.executed["get_order"] += 1
            return {"status": self.statuses.get(order_id, "delivered"), "amount": AMOUNTS[order_id]}

        async def refund_order(order_id: str, amount: int) -> dict[str, Any]:
            self.executed["refund_order"] += 1
            self.refunds[order_id] += 1
            return {"status": self.refund_status.get(order_id, "refunded")}

        self.registry.register("get_order", get_order, {}, effect="read")
        self.registry.register("refund_order", refund_order, {}, effect=refund_effect)


class ScriptedLLM:
    """Routes 'Refund order N' to skill_1 and plays the refund agent's policy otherwise."""

    def __init__(self, varied_answers: bool = False) -> None:
        self.varied = varied_answers
        self.finals = 0
        self.calls = 0

    async def complete(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> Reply:
        self.calls += 1
        first = messages[0].content
        if first.startswith("You route"):
            return self._route(first)
        return self._agent(messages)

    def _route(self, prompt: str) -> Reply:
        request = prompt.rsplit("Request: ", 1)[1]
        match = re.search(r"Refund order (\d+)", request)
        body: dict[str, Any]
        if match and "skill_1" in prompt:
            body = {"skill": "skill_1", "params": {"order_id": match.group(1)}}
        else:
            body = {"skill": None, "params": {}}
        return Reply(json.dumps(body), tokens=ROUTE_TOKENS)

    def _agent(self, messages: Sequence[Message]) -> Reply:
        order = re.search(r"(\d{4})", messages[0].content)
        assert order is not None
        order_id = order.group(1)
        last = messages[-1]
        if last.role == "user":
            return self._call(messages, "get_order", {"order_id": order_id})
        result = json.loads(last.content)
        refund_calls = sum(1 for m in messages for c in m.tool_calls if c.name == "refund_order")
        if "amount" in result:
            if result["status"] != "delivered":
                return self._final(f"Cannot refund order {order_id}: {result['status']}.")
            return self._call(
                messages, "refund_order", {"order_id": order_id, "amount": result["amount"]}
            )
        if result.get("status") == "pending_review" and refund_calls == 1:
            return self._call(
                messages, "refund_order", {"order_id": order_id, "amount": AMOUNTS[order_id]}
            )
        if result.get("status") == "pending_review":
            return self._final(f"Refund for order {order_id} is pending review.")
        return self._final(f"Refunded {AMOUNTS[order_id]} for order {order_id}.")

    def _call(self, messages: Sequence[Message], name: str, args: dict[str, Any]) -> Reply:
        call = ToolCallReq(f"call_{len(messages)}", name, args)
        return Reply("", tool_calls=(call,), tokens=AGENT_TOKENS)

    def _final(self, text: str) -> Reply:
        self.finals += 1
        shown = f"Done #{self.finals}" if self.varied else text
        return Reply(shown, tokens=AGENT_TOKENS)


async def refund_agent(
    request: str, llm: LLMClient, tools: ToolCaller, history: Sequence[Message]
) -> str:
    messages = list(history) or [Message("user", request)]
    for _ in range(8):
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
    raise RuntimeError("agent did not finish")
