"""An ``LLMClient`` over the Anthropic Messages API, restricted to Haiku and capped by a budget.

The SDK client is injected (an ``anthropic.AsyncAnthropic`` or anything with an async
``messages.create``), so this module imports nothing third-party and tests never touch the network.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from agent_jit.ir import Message, Reply, ToolCallReq
from agent_jit.tools import ToolSpec

ALLOWED_MODELS = frozenset({"claude-haiku-5-5"})


class BudgetExceeded(Exception):
    """The token budget is used up; no further call was made."""


def _tool_json(spec: ToolSpec) -> dict[str, Any]:
    schema = dict(spec.schema)
    description = str(schema.pop("description", ""))
    return {"name": spec.name, "description": description, "input_schema": schema}


def _messages_json(messages: Sequence[Message]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for message in messages:
        if message.role == "tool":
            block = {
                "type": "tool_result",
                "tool_use_id": message.tool_call_id,
                "content": message.content,
            }
            last = out[-1] if out else None
            if last and last["role"] == "user" and isinstance(last["content"], list):
                last["content"].append(block)  # parallel results share one user message
            else:
                out.append({"role": "user", "content": [block]})
        elif message.role == "assistant" and message.tool_calls:
            blocks: list[dict[str, Any]] = []
            if message.content:
                blocks.append({"type": "text", "text": message.content})
            blocks.extend(
                {"type": "tool_use", "id": c.id, "name": c.name, "input": dict(c.args)}
                for c in message.tool_calls
            )
            out.append({"role": "assistant", "content": blocks})
        else:
            out.append({"role": message.role, "content": message.content})
    return out


def _tokens(usage: Any) -> int:
    kinds = (
        "input_tokens",
        "output_tokens",
        "cache_creation_input_tokens",
        "cache_read_input_tokens",
    )
    return sum(int(getattr(usage, kind, 0) or 0) for kind in kinds)


class AnthropicLLM:
    def __init__(
        self, client: Any, model: str, budget_tokens: int, max_output_tokens: int = 1024
    ) -> None:
        if model not in ALLOWED_MODELS:
            raise ValueError(f"model not allowed: {model!r}; allowed: {sorted(ALLOWED_MODELS)}")
        self._client = client
        self._model = model
        self._budget = budget_tokens
        self._max_output = max_output_tokens
        self.tokens_used = 0
        self.calls = 0

    async def complete(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> Reply:
        if self.tokens_used >= self._budget:
            raise BudgetExceeded(f"used {self.tokens_used} of {self._budget} tokens")
        tool_json = [_tool_json(spec) for spec in tools]
        if tool_json:
            tool_json[-1]["cache_control"] = {"type": "ephemeral"}  # cache the whole tool list
        kwargs: dict[str, Any] = {
            "model": self._model,
            "max_tokens": self._max_output,
            "messages": _messages_json(messages),
        }
        if tool_json:
            kwargs["tools"] = tool_json
        response = await self._client.messages.create(**kwargs)
        self.calls += 1
        used = _tokens(response.usage)
        self.tokens_used += used
        text = "".join(b.text for b in response.content if b.type == "text")
        calls = tuple(
            ToolCallReq(b.id, b.name, dict(b.input))
            for b in response.content
            if b.type == "tool_use"
        )
        return Reply(text, calls, used)
