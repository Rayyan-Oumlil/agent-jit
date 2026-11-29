"""The Anthropic client adapter, tested with a fake SDK client (no network, no key)."""

from types import SimpleNamespace
from typing import Any

import pytest

from agent_jit.adapters.anthropic import ALLOWED_MODELS, AnthropicLLM, BudgetExceeded, cost_usd
from agent_jit.ir import Message, ToolCallReq
from agent_jit.tools import ToolSpec

MODEL = "claude-haiku-5-5"


def response(*blocks: Any, inp: int = 10, out: int = 5, cw: int = 0, cr: int = 0) -> Any:
    usage = SimpleNamespace(
        input_tokens=inp,
        output_tokens=out,
        cache_creation_input_tokens=cw,
        cache_read_input_tokens=cr,
    )
    return SimpleNamespace(content=list(blocks), usage=usage)


def text(value: str) -> Any:
    return SimpleNamespace(type="text", text=value)


def tool_use(id_: str, name: str, args: dict[str, Any]) -> Any:
    return SimpleNamespace(type="tool_use", id=id_, name=name, input=args)


class FakeClient:
    def __init__(self, *responses: Any) -> None:
        self.responses = list(responses)
        self.requests: list[dict[str, Any]] = []
        self.messages = SimpleNamespace(create=self._create)

    async def _create(self, **kwargs: Any) -> Any:
        self.requests.append(kwargs)
        return self.responses.pop(0)


TOOLS = (
    ToolSpec("a__read", {"type": "object", "properties": {}, "description": "Read."}, "read"),
    ToolSpec("a__write", {"type": "object", "properties": {}, "description": "Write."}),
)


def test_only_haiku_is_allowed() -> None:
    assert {MODEL} == ALLOWED_MODELS
    with pytest.raises(ValueError, match="not allowed"):
        AnthropicLLM(FakeClient(), "claude-opus-5-5", budget_tokens=100)


async def test_converts_messages_and_tools() -> None:
    client = FakeClient(response(text("ok")))
    llm = AnthropicLLM(client, MODEL, budget_tokens=100_000)
    history = [
        Message("user", "hi"),
        Message("assistant", "", tool_calls=(ToolCallReq("c1", "a__read", {"x": 1}),)),
        Message("tool", '{"v": 2}', tool_call_id="c1"),
    ]
    await llm.complete(history, TOOLS)
    sent = client.requests[0]
    assert sent["model"] == MODEL
    assert sent["messages"][0] == {"role": "user", "content": "hi"}
    assert sent["messages"][1]["content"] == [
        {"type": "tool_use", "id": "c1", "name": "a__read", "input": {"x": 1}}
    ]
    assert sent["messages"][2] == {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "c1", "content": '{"v": 2}'}],
    }
    assert sent["tools"][0] == {
        "name": "a__read",
        "description": "Read.",
        "input_schema": {"type": "object", "properties": {}},
    }
    assert "cache_control" not in sent["tools"][0]
    assert sent["tools"][-1]["cache_control"] == {"type": "ephemeral"}


async def test_reply_carries_tool_calls_and_all_token_kinds() -> None:
    client = FakeClient(
        response(text("thinking"), tool_use("c9", "a__read", {"k": "v"}), inp=10, out=5, cw=3, cr=2)
    )
    reply = await AnthropicLLM(client, MODEL, budget_tokens=100_000).complete(
        [Message("user", "hi")], TOOLS
    )
    assert reply.content == "thinking"
    assert reply.tool_calls == (ToolCallReq("c9", "a__read", {"k": "v"}),)
    assert reply.tokens == 20


async def test_budget_is_checked_before_each_call() -> None:
    client = FakeClient(response(text("one"), inp=1000, out=500), response(text("two")))
    llm = AnthropicLLM(client, MODEL, budget_tokens=1500, max_output_tokens=100)
    await llm.complete([Message("user", "hi")], TOOLS)
    assert llm.tokens_used == 1500
    with pytest.raises(BudgetExceeded):
        await llm.complete([Message("user", "again")], TOOLS)
    assert len(client.requests) == 1
    assert llm.calls == 1


async def test_a_call_that_could_overshoot_the_budget_is_refused_before_it_is_made() -> None:
    client = FakeClient(response(text("x")), response(text("y")))
    llm = AnthropicLLM(client, MODEL, budget_tokens=500, max_output_tokens=400)
    with pytest.raises(BudgetExceeded):
        await llm.complete([Message("user", "x" * 3000)], ())
    assert client.requests == []
    await llm.complete([Message("user", "hi")], ())
    assert len(client.requests) == 1


async def test_history_with_tool_blocks_still_declares_the_tools_it_mentions() -> None:
    client = FakeClient(response(text("ok")))
    history = [
        Message("user", "hi"),
        Message("assistant", "", tool_calls=(ToolCallReq("c1", "a__read", {}),)),
        Message("tool", "{}", tool_call_id="c1"),
    ]
    await AnthropicLLM(client, MODEL, 100_000).complete(history, ())
    assert [t["name"] for t in client.requests[0]["tools"]] == ["a__read"]


async def test_usage_is_tracked_per_token_kind() -> None:
    client = FakeClient(
        response(text("a"), inp=10, out=5, cw=3, cr=2), response(text("b"), inp=1, out=1, cr=4)
    )
    llm = AnthropicLLM(client, MODEL, 100_000)
    await llm.complete([Message("user", "x")], ())
    await llm.complete([Message("user", "y")], ())
    assert llm.usage == {"input": 11, "output": 6, "cache_write": 3, "cache_read": 6}
    assert llm.tokens_used == 26


def test_cost_usd_prices_each_token_kind() -> None:
    usage = {
        "input": 1_000_000,
        "output": 1_000_000,
        "cache_write": 1_000_000,
        "cache_read": 1_000_000,
    }
    assert cost_usd(usage) == pytest.approx(0.10 + 0.50 + 0.125 + 0.01)


async def test_dollar_budget_refuses_a_call_that_could_exceed_it() -> None:
    client = FakeClient(response(text("x"), inp=1000, out=1000), response(text("y")))
    llm = AnthropicLLM(client, MODEL, budget_tokens=10**9, budget_usd=0.001, max_output_tokens=1000)
    await llm.complete([Message("user", "hi")], ())
    assert llm.spent_usd == pytest.approx(0.0006)
    with pytest.raises(BudgetExceeded, match="USD"):
        await llm.complete([Message("user", "again")], ())
    assert len(client.requests) == 1


async def test_cache_reads_cost_a_tenth_so_they_fit_a_dollar_budget() -> None:
    client = FakeClient(response(text("x"), inp=0, out=0, cr=1_000_000), response(text("y")))
    llm = AnthropicLLM(client, MODEL, budget_tokens=10**9, budget_usd=0.05, max_output_tokens=100)
    await llm.complete([Message("user", "hi")], ())
    assert llm.spent_usd == pytest.approx(0.01)
    await llm.complete([Message("user", "again")], ())  # still under 0.05: allowed
    assert len(client.requests) == 2
