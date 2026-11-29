"""Find the value that tells two families of runs apart, so one skill can branch on it."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from agent_jit.guards import MAX_EQUALS_LENGTH, nodes
from agent_jit.ir import Trace
from agent_jit.provenance import extract, strict_eq

Path = tuple[str | int, ...]


@dataclass(frozen=True)
class Discriminator:
    """``values`` maps a group's tool sequence to the value at ``step``/``path`` selecting it."""

    step: int
    path: Path
    values: Mapping[tuple[str, ...], str | bool]


def _eligible(value: Any) -> bool:
    """The same kind of value an equality guard can hold: a bool or a short word without digits."""
    if isinstance(value, bool):
        return True
    return (
        isinstance(value, str)
        and 0 < len(value) <= MAX_EQUALS_LENGTH
        and not any(c.isdigit() for c in value)
    )


def split_index(keys: Sequence[tuple[str, ...]]) -> int | None:
    """First index where the sequences differ, or None if one is a prefix of another."""
    for i in range(min(len(k) for k in keys)):
        if len({k[i] for k in keys}) > 1:
            return i
    return None


def _group_value(group: Sequence[Trace], step: int, path: Path) -> Any:
    """The one value every trace of ``group`` has at ``path``; raises LookupError if none."""
    values = [extract(t.steps[step].result, path) for t in group]
    if not _eligible(values[0]) or not all(strict_eq(values[0], v) for v in values[1:]):
        raise LookupError("not constant or not eligible")
    return values[0]


def find_discriminator(groups: Sequence[Sequence[Trace]]) -> Discriminator | None:
    """A prefix-step value that is constant inside each group and different between groups."""
    if len(groups) < 2 or any(not g for g in groups):
        return None
    keys = [tuple(s.tool for s in g[0].steps) for g in groups]
    if len(set(keys)) != len(keys):
        return None
    split = split_index(keys)
    if split is None:
        return None
    found_all: list[Discriminator] = []
    for step in range(split):
        if not all(t.steps[step].ok for g in groups for t in g):
            continue
        for path in nodes(groups[0][0].steps[step].result):
            try:
                found = [_group_value(g, step, path) for g in groups]
            except LookupError:
                continue
            if len({(type(v), v) for v in found}) == len(found):
                found_all.append(Discriminator(step, path, dict(zip(keys, found, strict=True))))
    # Two different values that both separate the groups may be a coincidence: refuse.
    return found_all[0] if len(found_all) == 1 else None
