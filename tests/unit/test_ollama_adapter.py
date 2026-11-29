"""The Ollama client, tested with an injected transport (no server needed)."""

from typing import Any

from agent_jit.adapters.ollama import OllamaLLM
from agent_jit.ir import Message, ToolCallReq
from agent_jit.tools import ToolSpec

SPEC = ToolSpec(
    "get_order",
    {
        "type": "object",
        "properties": {"order_id": {"type": "string"}},
        "required": ["order_id"],
        "description": "Look up an order.",
    },
    "read",
)


class FakeServer:
    def __init__(self, *replies: dict[str, Any]) -> None:
        self.replies = list(replies)
        self.bodies: list[dict[str, Any]] = []

    def __call__(self, body: dict[str, Any]) -> dict[str, Any]:
        self.bodies.append(body)
        return self.replies.pop(0)


def reply(
    content: str = "", calls: list[dict[str, Any]] | None = None, p: int = 7, e: int = 3
) -> Any:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = calls
    return {"message": message, "prompt_eval_count": p, "eval_count": e}


async def test_request_uses_ollama_format_and_deterministic_options() -> None:
    server = FakeServer(reply("hello"))
    await OllamaLLM("m", post=server).complete([Message("user", "hi")], [SPEC])
    body = server.bodies[0]
    assert body["model"] == "m"
    assert body["stream"] is False
    assert body["think"] is False
    assert body["options"]["temperature"] == 0
    assert body["messages"] == [{"role": "user", "content": "hi"}]
    assert body["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "get_order",
                "description": "Look up an order.",
                "parameters": {
                    "type": "object",
                    "properties": {"order_id": {"type": "string"}},
                    "required": ["order_id"],
                },
            },
        }
    ]


async def test_tool_history_is_converted_with_the_tool_name() -> None:
    server = FakeServer(reply("done"))
    history = [
        Message("user", "go"),
        Message("assistant", "", tool_calls=(ToolCallReq("c1", "get_order", {"order_id": "1"}),)),
        Message("tool", '{"status": "ok"}', tool_call_id="c1"),
    ]
    await OllamaLLM("m", post=server).complete(history, [SPEC])
    sent = server.bodies[0]["messages"]
    assert sent[1] == {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"function": {"name": "get_order", "arguments": {"order_id": "1"}}}],
    }
    assert sent[2] == {"role": "tool", "tool_name": "get_order", "content": '{"status": "ok"}'}


async def test_reply_tool_calls_get_ids_and_string_arguments_are_parsed() -> None:
    server = FakeServer(
        reply(calls=[{"function": {"name": "get_order", "arguments": '{"order_id": "9"}'}}])
    )
    result = await OllamaLLM("m", post=server).complete([Message("user", "x")], [SPEC])
    (call,) = result.tool_calls
    assert (call.name, dict(call.args)) == ("get_order", {"order_id": "9"})
    assert call.id.startswith("call_")


async def test_tokens_are_the_servers_counts_and_accumulate() -> None:
    llm = OllamaLLM("m", post=FakeServer(reply(p=10, e=4), reply(p=6, e=1)))
    first = await llm.complete([Message("user", "a")], [])
    await llm.complete([Message("user", "b")], [])
    assert first.tokens == 14
    assert llm.tokens_used == 21
    assert llm.calls == 2


async def test_no_tools_key_when_the_tool_list_is_empty() -> None:
    server = FakeServer(reply("x"))
    await OllamaLLM("m", post=server).complete([Message("user", "a")], [])
    assert "tools" not in server.bodies[0]
