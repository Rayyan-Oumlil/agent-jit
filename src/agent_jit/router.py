"""Pick a compiled skill for a request with one LLM call, and distrust the answer.

The model may only choose a skill and copy parameter values out of the request. Anything else,
including a value that does not literally appear in the request, means "no route" and the plain
agent runs.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from agent_jit.compiler import CompiledSkill
from agent_jit.ir import Message
from agent_jit.provenance import Param, find_in_request, literal_fits, request_shape
from agent_jit.tools import LLMClient

_INTEGER = re.compile(r"-?[0-9]+")
_DECIMAL = re.compile(r"-?[0-9]+(\.[0-9]+)?")
_CASE_CHANGING = frozenset({"lower", "upper"})


@dataclass(frozen=True)
class Route:
    skill: CompiledSkill
    params: Mapping[str, Any]


def _prompt(request: str, skills: Sequence[CompiledSkill]) -> str:
    lines = [
        "You route a user request to a saved skill, or to none.",
        'Reply with JSON only: {"skill": "<name>" or null, "params": {"<name>": <value>}}.',
        "Use null when no skill clearly fits. Copy parameter values exactly from the request.",
        "Skills:",
    ]
    for skill in skills:
        params = ", ".join(f"{p.name} ({p.kind})" for p in skill.params) or "none"
        lines.append(f"- {skill.name}: e.g. {skill.example_request!r}; parameters: {params}")
    lines.append(f"Request: {request}")
    return "\n".join(lines)


def _number_text(value: Any, kind: str) -> tuple[Any, str] | None:
    """Normalize an int or float parameter; returns (value, text it should appear as)."""
    if isinstance(value, bool):
        return None
    if kind == "int":
        if isinstance(value, int):
            return value, str(value)
        if isinstance(value, str) and _INTEGER.fullmatch(value):
            return int(value), value
        return None
    if isinstance(value, int | float):
        number = float(value)
        return (number, repr(value)) if math.isfinite(number) else None
    if isinstance(value, str) and _DECIMAL.fullmatch(value):
        return float(value), value
    return None


def _validate(param: Param, value: Any, request: str) -> tuple[bool, Any, str]:
    """(valid, normalized value, the exact text of the request it was found in)."""
    if param.kind == "str":
        if not isinstance(value, str):
            return False, None, ""
        normalized, text = value, value
        if param.transform.startswith("removeprefix:") and not value.startswith(
            param.transform[len("removeprefix:") :]
        ):
            return False, None, ""
    else:
        parsed = _number_text(value, param.kind)
        if parsed is None:
            return False, None, ""
        normalized, text = parsed
    found = find_in_request(request, text, param.transform in _CASE_CHANGING)
    return (found is not None), normalized, found or ""


def _parse(content: str) -> tuple[str, dict[str, Any]] | None:
    try:
        reply = json.loads(content)
    except json.JSONDecodeError:
        return None
    if not isinstance(reply, dict):
        return None
    name, params = reply.get("skill"), reply.get("params")
    if not isinstance(name, str) or not isinstance(params, dict):
        return None
    return name, params


def _fits_shape(skill: CompiledSkill, request: str, literals: list[tuple[str, str]]) -> bool:
    """A parameter cannot stretch over more words than it had when learned, and the rest of the
    request must equal a learned request shape."""
    by_name = {p.name: p for p in skill.params}
    if not all(literal_fits(by_name[name].texts, literal) for name, literal in literals):
        return False
    try:
        return request_shape(request, literals) in skill.request_shapes
    except ValueError:
        return False


async def route(
    llm: LLMClient, request: str, skills: Sequence[CompiledSkill]
) -> tuple[Route | None, int]:
    """Ask the model for a skill; returns the validated route (or None) and the tokens spent."""
    if not skills:
        return None, 0
    reply = await llm.complete([Message("user", _prompt(request, skills))], [])
    parsed = _parse(reply.content)
    if parsed is None:
        return None, reply.tokens
    name, given = parsed
    skill = next((s for s in skills if s.name == name), None)
    if skill is None or set(given) != {p.name for p in skill.params}:
        return None, reply.tokens
    checked: dict[str, Any] = {}
    literals: list[tuple[str, str]] = []
    for param in skill.params:
        ok, normalized, literal = _validate(param, given[param.name], request)
        if not ok:
            return None, reply.tokens
        checked[param.name] = normalized
        literals.append((param.name, literal))
    # The model picks the skill, so nothing it says may make a skill run for a request unlike the
    # ones it was learned from: a writing skill could act on the wrong intent, and a read-only one
    # would answer "Cancel order 9" without cancelling. The check is plain text, not an opinion.
    if not _fits_shape(skill, request, literals):
        return None, reply.tokens
    return Route(skill, checked), reply.tokens
