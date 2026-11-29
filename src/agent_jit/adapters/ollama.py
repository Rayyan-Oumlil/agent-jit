"""An ``LLMClient`` over a local Ollama server (``/api/chat``), with the server's own token counts.

``prompt_eval_count`` counts the prompt tokens Ollama actually evaluated; when it can reuse an
earlier identical prefix from its cache it reports fewer, so these counts can understate the size of
a prompt. That affects every system compared the same way.
"""

from __future__ import annotations

import asyncio
import json
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from typing import Any

from agent_jit.ir import Message, Reply, ToolCallReq
from agent_jit.tools import ToolSpec

HOST = "http://localhost:11434"
MAX_NEW_TOKENS = 768
Post = Callable[[dict[str, Any]], dict[str, Any]]


def _tool_json(spec: ToolSpec) -> dict[str, Any]:
    schema = dict(spec.schema)
    description = str(schema.pop("description", ""))
    parameters = {"type": "object", "properties": {}, **schema}
    return {
        "type": "function",
        "function": {"name": spec.name, "description": description, "parameters": parameters},
    }


def _messages_json(messages: Sequence[Message]) -> list[dict[str, Any]]:
    names: dict[str, str] = {}
    out: list[dict[str, Any]] = []
    for message in messages:
        if message.role == "tool":
            name = names.get(message.tool_call_id or "", "")
            out.append({"role": "tool", "tool_name": name, "content": message.content})
        elif message.role == "assistant" and message.tool_calls:
            for call in message.tool_calls:
                names[call.id] = call.name
            calls = [
                {"function": {"name": c.name, "arguments": dict(c.args)}}
                for c in message.tool_calls
            ]
            out.append({"role": "assistant", "content": message.content, "tool_calls": calls})
        else:
            out.append({"role": message.role, "content": message.content})
    return out


def _default_post(body: dict[str, Any], timeout: float = 600) -> dict[str, Any]:
    def send(payload: dict[str, Any]) -> dict[str, Any]:
        request = urllib.request.Request(
            HOST + "/api/chat", json.dumps(payload).encode(), {"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
            parsed: dict[str, Any] = json.loads(response.read())
        return parsed

    try:
        return send(body)
    except urllib.error.HTTPError as exc:
        if exc.code != 400 or "think" not in body:
            raise
        return send({k: v for k, v in body.items() if k != "think"})  # no thinking switch


class OllamaLLM:
    def __init__(
        self,
        model: str,
        num_ctx: int = 8192,
        post: Post | None = None,
        max_new: int = MAX_NEW_TOKENS,
    ) -> None:
        self._model = model
        self._num_ctx = num_ctx
        self._max_new = max_new
        self._post: Post = post or _default_post
        self.tokens_used = 0
        self.calls = 0

    async def complete(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> Reply:
        body: dict[str, Any] = {
            "model": self._model,
            "messages": _messages_json(messages),
            "stream": False,
            "think": False,
            "options": {
                "temperature": 0,
                "num_ctx": self._num_ctx,
                "num_predict": self._max_new,
            },
        }
        if tools:
            body["tools"] = [_tool_json(spec) for spec in tools]
        raw = await asyncio.to_thread(self._post, body)
        self.calls += 1
        used = int(raw.get("prompt_eval_count", 0)) + int(raw.get("eval_count", 0))
        self.tokens_used += used
        message = raw["message"]
        calls = []
        for i, call in enumerate(message.get("tool_calls") or []):
            fn = call["function"]
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                args = json.loads(args)
            calls.append(ToolCallReq(f"call_{self.calls}_{i}", fn["name"], dict(args)))
        return Reply(message.get("content", "") or "", tuple(calls), used)
