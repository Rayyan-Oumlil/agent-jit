"""An ``LLMClient`` over the Anthropic Messages API, restricted to Haiku and capped by a budget.

The SDK client is injected (an ``anthropic.AsyncAnthropic`` or anything with an async
``messages.create``), so this module imports nothing third-party and tests never touch the network.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from agent_jit.ir import Message, Reply, ToolCallReq
from agent_jit.tools import ToolSpec

ALLOWED_MODELS = frozenset({"claude-haiku-5-5"})

# Estimated list prices in USD per million tokens for claude-haiku-5-5, prompts up to 100k tokens
# (platform.claude.com/docs/en/about-claude/pricing, read 2026-11-29). An estimate: an account's
# real rates may differ, and prompts over 100k tokens are priced higher.
PRICE_PER_MTOK = {"input": 0.10, "output": 0.50, "cache_write": 0.125, "cache_read": 0.01}


def cost_usd(usage: dict[str, int]) -> float:
    return sum(usage.get(kind, 0) * price for kind, price in PRICE_PER_MTOK.items()) / 1_000_000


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


_USAGE_FIELDS = {
    "input": "input_tokens",
    "output": "output_tokens",
    "cache_write": "cache_creation_input_tokens",
    "cache_read": "cache_read_input_tokens",
}


def _tokens(usage: Any) -> int:
    return sum(int(getattr(usage, field, 0) or 0) for field in _USAGE_FIELDS.values())


def _declared_tools(messages: Sequence[Message]) -> list[dict[str, Any]]:
    """Bare definitions for tools named in the history, for requests that pass no tool list."""
    names = dict.fromkeys(c.name for m in messages for c in m.tool_calls)
    return [{"name": n, "description": "", "input_schema": {"type": "object"}} for n in names]


class AnthropicLLM:
    def __init__(
        self,
        client: Any,
        model: str,
        budget_tokens: int,
        max_output_tokens: int = 1024,
        budget_usd: float | None = None,
    ) -> None:
        if model not in ALLOWED_MODELS:
            raise ValueError(f"model not allowed: {model!r}; allowed: {sorted(ALLOWED_MODELS)}")
        self._client = client
        self._model = model
        self._budget = budget_tokens
        self._max_output = max_output_tokens
        self._budget_usd = budget_usd
        self._usage = {"input": 0, "output": 0, "cache_write": 0, "cache_read": 0}
        self._calls = 0

    @property
    def usage(self) -> dict[str, int]:
        """Tokens by kind, since each kind is priced differently."""
        return dict(self._usage)

    @property
    def tokens_used(self) -> int:
        return sum(self._usage.values())

    @property
    def spent_usd(self) -> float:
        return cost_usd(self._usage)

    @property
    def calls(self) -> int:
        return self._calls

    async def complete(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> Reply:
        tool_json = [_tool_json(spec) for spec in tools] or _declared_tools(messages)
        if tools:
            tool_json[-1]["cache_control"] = {"type": "ephemeral"}  # cache the whole tool list
        kwargs: dict[str, Any] = {
            "model": self._model,
            "max_tokens": self._max_output,
            "messages": _messages_json(messages),
        }
        if tool_json:
            kwargs["tools"] = tool_json
        # A rough size (3 characters per token) plus the largest possible reply: refuse a call
        # that could take the spend past the budget, instead of noticing afterwards.
        prompt_estimate = len(json.dumps(kwargs)) // 3
        estimate = prompt_estimate + self._max_output
        if self.tokens_used + estimate > self._budget:
            raise BudgetExceeded(
                f"used {self.tokens_used} of {self._budget} tokens; next call could use {estimate}"
            )
        if self._budget_usd is not None:  # priced as if nothing were cached: the safe side
            worst = (
                prompt_estimate * PRICE_PER_MTOK["cache_write"]
                + self._max_output * PRICE_PER_MTOK["output"]
            ) / 1_000_000
            if self.spent_usd + worst > self._budget_usd:
                raise BudgetExceeded(
                    f"spent {self.spent_usd:.4f} of {self._budget_usd} USD; "
                    f"next call could cost {worst:.4f}"
                )
        response = await self._client.messages.create(**kwargs)
        self._calls += 1
        usage = response.usage
        for kind, field in _USAGE_FIELDS.items():
            self._usage[kind] += int(getattr(usage, field, 0) or 0)
        text = "".join(b.text for b in response.content if b.type == "text")
        calls = tuple(
            ToolCallReq(b.id, b.name, dict(b.input))
            for b in response.content
            if b.type == "tool_use"
        )
        return Reply(text, calls, _tokens(usage))
