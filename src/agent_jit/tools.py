"""Tool registry and the protocols the rest of the package depends on."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from agent_jit.ir import Effect, Message, Reply


@dataclass(frozen=True)
class ToolSpec:
    name: str
    schema: Mapping[str, Any]
    effect: Effect = "write"
    idempotency_param: str | None = None


def schema_hash(spec: ToolSpec) -> str:
    """A short fingerprint of everything about a tool that a compiled skill depends on."""
    body = json.dumps(
        {
            "name": spec.name,
            "schema": spec.schema,
            "effect": spec.effect,
            "idempotency_param": spec.idempotency_param,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(body.encode("utf-8")).hexdigest()[:16]


class ToolCaller(Protocol):
    def specs(self) -> tuple[ToolSpec, ...]: ...

    def spec(self, name: str) -> ToolSpec: ...

    async def call(self, name: str, args: Mapping[str, Any]) -> Any: ...


class LLMClient(Protocol):
    async def complete(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> Reply: ...


Agent = Callable[[str, LLMClient, ToolCaller, Sequence[Message]], Awaitable[str]]


class ToolRegistry:
    def __init__(self) -> None:
        self._specs: dict[str, ToolSpec] = {}
        self._fns: dict[str, Callable[..., Awaitable[Any]]] = {}

    def register(
        self,
        name: str,
        fn: Callable[..., Awaitable[Any]],
        schema: Mapping[str, Any],
        effect: Effect = "write",
        idempotency_param: str | None = None,
    ) -> None:
        if name in self._specs:
            raise ValueError(f"tool already registered: {name}")
        self._specs[name] = ToolSpec(name, schema, effect, idempotency_param)
        self._fns[name] = fn

    def specs(self) -> tuple[ToolSpec, ...]:
        return tuple(self._specs.values())

    def spec(self, name: str) -> ToolSpec:
        try:
            return self._specs[name]
        except KeyError:
            raise KeyError(f"unknown tool: {name}") from None

    async def call(self, name: str, args: Mapping[str, Any]) -> Any:
        self.spec(name)
        return await self._fns[name](**args)
