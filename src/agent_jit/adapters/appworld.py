"""Expose AppWorld's APIs as discrete tools.

AppWorld agents normally write Python against ``apis.<app>.<api>``. This adapter instead turns
each documented API (the function-calling docs) into a tool, runs it through ``world.execute`` and
returns the parsed response, so a tool-calling agent, and agent-jit, can work with it.
"""

from __future__ import annotations

import ast
import json
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from agent_jit.ir import Effect, ToolRejected
from agent_jit.tools import ToolSpec

_READ_PREFIXES = ("show_", "search_")


class WorldLike(Protocol):
    def execute(self, code: str) -> str: ...


def classify_effect(tool_name: str) -> Effect:
    """``read`` for lookups and login, ``write`` for everything else, including unknown names."""
    api = tool_name.rpartition("__")[2]
    if api == "login" or api.startswith(_READ_PREFIXES):
        return "read"
    return "write"


def specs_from_docs(docs: Sequence[Mapping[str, Any]]) -> tuple[ToolSpec, ...]:
    specs = []
    for doc in docs:
        fn = doc["function"]
        schema = {**fn.get("parameters", {}), "description": fn.get("description", "")}
        specs.append(ToolSpec(fn["name"], schema, classify_effect(fn["name"])))
    return tuple(specs)


_JSON_SCALARS = (str, bool, int, float, type(None))


def _is_json(value: Any, depth: int = 0) -> bool:
    """True for plain JSON values only: their ``repr`` is a safe literal to embed in code."""
    if depth > 50:
        return False
    if type(value) in _JSON_SCALARS:
        return True
    if type(value) in (list, tuple):
        return all(_is_json(v, depth + 1) for v in value)
    if type(value) is dict:
        return all(type(k) is str and _is_json(v, depth + 1) for k, v in value.items())
    return False


def _parse(output: str) -> Any:
    text = output.strip()
    for parser in (json.loads, ast.literal_eval):
        try:
            parsed = parser(text)
        except (ValueError, SyntaxError, RecursionError, MemoryError):
            continue
        # Plain, shallow JSON only: how deep a parser goes before it gives up depends on the Python
        # version, and a hostile nesting must not reach the trace store as a structure.
        return parsed if _is_json(parsed) else text
    return text


class AppWorldTools:
    def __init__(self, world: WorldLike, docs: Sequence[Mapping[str, Any]]) -> None:
        self._world = world
        self._specs = {spec.name: spec for spec in specs_from_docs(docs)}

    def specs(self) -> tuple[ToolSpec, ...]:
        return tuple(self._specs.values())

    def spec(self, name: str) -> ToolSpec:
        try:
            return self._specs[name]
        except KeyError:
            raise KeyError(f"unknown tool: {name}") from None

    async def call(self, name: str, args: Mapping[str, Any]) -> Any:
        self.spec(name)  # unknown names never reach world.execute
        if not _is_json(dict(args)):
            raise ToolRejected("arguments must be plain JSON values")
        app, _, api = name.partition("__")
        output = self._world.execute(f"print(apis.{app}.{api}(**{dict(args)!r}))")
        if output.startswith("Execution failed"):
            raise ToolRejected(output.strip().splitlines()[-1])
        return _parse(output)
