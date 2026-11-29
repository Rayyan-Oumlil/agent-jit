"""Daikon-style guards: conservative invariants that held in every successful trace.

A missing guard can let a wrong action fire; an extra guard only causes a fallback. So the
synthesizer leans towards more guards, but ``equals`` and ``length`` are limited to values that
are plausibly decisions (booleans, short word-like strings, list sizes) so ordinary data does not
trip them.
"""

from __future__ import annotations

import datetime
import re
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from agent_jit.ir import Refusal, Trace
from agent_jit.provenance import extract, strict_eq

Kind = Literal["type", "non_null", "non_empty", "equals", "length", "sign", "format"]
Path = tuple[str | int, ...]

MAX_EQUALS_LENGTH = 32
_FORMATS: dict[str, re.Pattern[str]] = {
    "uuid": re.compile(
        r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
    ),
    "email": re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+"),
    "iso_date": re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}"),
    "digits": re.compile(r"[0-9]+"),
}


@dataclass(frozen=True)
class Guard:
    step: int
    path: Path
    kind: Kind
    expected: Any


def _is_number(v: Any) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool)


def _sign(v: int | float) -> int:
    return (v > 0) - (v < 0)


def _matches_format(value: Any, fmt: str) -> bool:
    if not isinstance(value, str) or fmt not in _FORMATS:
        return False
    if not _FORMATS[fmt].fullmatch(value):
        return False
    if fmt == "iso_date":
        try:
            datetime.date.fromisoformat(value)
        except ValueError:
            return False
    return True


def check(guard: Guard, result: Any) -> bool:
    """True when ``result`` satisfies ``guard``. A missing path is False."""
    try:
        value = extract(result, guard.path)
    except LookupError:
        return False
    kind = guard.kind
    if kind == "type":
        return bool(type(value).__name__ == guard.expected)
    if kind == "non_null":
        return value is not None
    if kind == "non_empty":
        return isinstance(value, str | list | dict) and len(value) > 0
    if kind == "equals":
        return strict_eq(value, guard.expected)
    if kind == "length":
        return isinstance(value, list) and bool(len(value) == guard.expected)
    if kind == "sign":
        return _is_number(value) and bool(_sign(value) == guard.expected)
    if kind == "format":
        return _matches_format(value, guard.expected)
    raise ValueError(f"unknown guard kind: {kind!r}")


def nodes(value: Any, path: Path = ()) -> Iterator[Path]:
    """Every path worth guarding: dict keys, and list index 0 only."""
    yield path
    if isinstance(value, dict):
        for k, v in value.items():
            yield from nodes(v, (*path, k))
    elif isinstance(value, list) and value:
        yield from nodes(value[0], (*path, 0))


def _node_guards(step: int, path: Path, values: list[Any], decisions: bool) -> list[Guard]:
    type_names = {type(v).__name__ for v in values}
    if len(type_names) != 1:
        return []
    (type_name,) = type_names
    first = values[0]
    guards = [Guard(step, path, "type", type_name)]
    if first is None:
        return guards
    guards.append(Guard(step, path, "non_null", True))
    if isinstance(first, str | list | dict) and all(len(v) > 0 for v in values):
        guards.append(Guard(step, path, "non_empty", True))
    if _is_number(first):
        signs = {_sign(v) for v in values}
        if len(signs) == 1:
            guards.append(Guard(step, path, "sign", signs.pop()))
    if isinstance(first, str):
        for fmt in _FORMATS:
            if all(_matches_format(v, fmt) for v in values):
                guards.append(Guard(step, path, "format", fmt))
                break
    if decisions and _is_decision_value(values):
        guards.append(Guard(step, path, "equals", first))
    if decisions and isinstance(first, list) and len({len(v) for v in values}) == 1:
        guards.append(Guard(step, path, "length", len(first)))
    return guards


def _is_decision_value(values: list[Any]) -> bool:
    first = values[0]
    if not all(strict_eq(first, v) for v in values[1:]):
        return False
    if isinstance(first, bool):
        return True
    return (
        isinstance(first, str)
        and len(first) <= MAX_EQUALS_LENGTH
        and not any(c.isdigit() for c in first)
    )


def _read_paths(extra: Collection[Path], result: Any) -> list[Path]:
    """Paths past list index 0 that a binding reads, with their ancestors and, for the list item
    reached, all of the item's own fields, so a reordered list fails a guard instead of binding
    the wrong item."""
    paths: list[Path] = []
    for path in extra:
        cut = max((i for i, k in enumerate(path) if isinstance(k, int) and k != 0), default=None)
        if cut is None:
            continue  # already covered by nodes()
        paths.extend(path[: n + 1] for n in range(len(path)))
        item = path[: cut + 1]
        try:
            paths.extend((*item, *rel) for rel in nodes(extract(result, item)))
        except LookupError:
            continue
    return paths


def synthesize(
    traces: Sequence[Trace], reads: Mapping[int, Collection[Path]] | None = None
) -> tuple[Guard, ...]:
    """Guards that held in every trace. Steps that failed in any trace get none.

    ``reads`` maps a step to the output paths the compiled code reads; those past list index 0 get
    guards too, which ``nodes`` alone would not produce."""
    if not traces:
        raise Refusal("no traces to synthesize guards from")
    first = traces[0]
    sequence = tuple(s.tool for s in first.steps)
    for t in traces[1:]:
        if tuple(s.tool for s in t.steps) != sequence:
            raise Refusal(f"tool sequence differs in run {t.run_id}")
    last_mutation = max((s.index for s in first.steps if s.effect != "read"), default=-1)
    guards: list[Guard] = []
    for i, step in enumerate(first.steps):
        if not all(t.steps[i].ok for t in traces):
            continue
        forced = set(_read_paths((reads or {}).get(i, ()), step.result))
        for path in dict.fromkeys([*nodes(step.result), *forced]):
            try:
                values = [extract(t.steps[i].result, path) for t in traces]
            except LookupError:
                continue
            # A list item that was picked by position is only trusted if it is still the same item,
            # so its fields get the identity (equals) guards even when no write follows.
            decisions = i <= last_mutation or path in forced
            guards.extend(_node_guards(i, path, values, decisions=decisions))
    return tuple(guards)
