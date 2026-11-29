"""A plain tool-calling loop: ask the model, run its tool calls, repeat until it answers."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from agent_jit.ir import Message, ToolRejected
from agent_jit.tools import LLMClient, ToolCaller


async def tool_loop_agent(
    request: str,
    llm: LLMClient,
    tools: ToolCaller,
    history: Sequence[Message],
    max_turns: int = 12,
) -> str:
    messages = list(history) or [Message("user", request)]
    for _ in range(max_turns):
        reply = await llm.complete(messages, tools.specs())
        if not reply.tool_calls:
            return reply.content
        messages.append(Message("assistant", reply.content, tool_calls=reply.tool_calls))
        for call in reply.tool_calls:
            result: Any
            try:
                result = await tools.call(call.name, call.args)
            except ToolRejected as exc:
                result = {"error": str(exc)}
            except KeyError as exc:  # a tool the model invented: tell it, do not abort
                result = {"error": str(exc.args[0]) if exc.args else "unknown tool"}
            messages.append(Message("tool", json.dumps(result, default=str), tool_call_id=call.id))
    raise RuntimeError("agent did not finish")
