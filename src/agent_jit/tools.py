"""Tool registry and the protocols the rest of the package depends on."""

from __future__ import annotations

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
