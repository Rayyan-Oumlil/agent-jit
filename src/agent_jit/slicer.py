"""Backward slicing: drop reads that nothing depends on, never the checks that guard a write."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from agent_jit.ir import Trace, TraceStep


def _leaves(value: Any) -> list[str]:
    """String forms of every scalar inside ``value`` (None excluded)."""
    if isinstance(value, dict):
        return [s for v in value.values() for s in _leaves(v)]
    if isinstance(value, list):
        return [s for v in value for s in _leaves(v)]
    if value is None:
        return []
    return [str(value)]


def _occurs(text: str, needle: str) -> bool:
    """``needle`` appears in ``text`` bounded by non-alphanumerics (any length)."""
    if not needle:
        return False
    start = text.find(needle)
    while start != -1:
        end = start + len(needle)
        if (start == 0 or not text[start - 1].isalnum()) and (
            end == len(text) or not text[end].isalnum()
        ):
            return True
        start = text.find(needle, start + 1)
    return False


def _is_mutating(step: TraceStep) -> bool:
    return step.effect != "read"


def slice_trace(trace: Trace) -> Trace:
    """Return a copy of ``trace`` without dead reads, steps re-indexed from 0.

    Kept: every mutating step (even a failed one) and every read that comes before the last
    mutating step, because it may be the check that made the write safe. Removed: failed reads,
    and reads after the last mutating step whose values reach neither the answer nor the
    arguments of a later kept step.
    """
    last_mutation = max((s.index for s in trace.steps if _is_mutating(s)), default=-1)
    needed: set[str] = set()
    kept: list[TraceStep] = []
    for step in reversed(trace.steps):
        if _is_mutating(step):
            keep = True
        elif not step.ok:
            keep = False
        elif step.index < last_mutation:
            keep = True
        else:
            produced = _leaves(step.result)
            keep = any(p in needed or _occurs(trace.answer, p) for p in produced)
        if keep:
            kept.append(step)
            needed.update(_leaves(dict(step.args)))
    ordered = reversed(kept)
    return replace(trace, steps=tuple(replace(s, index=i) for i, s in enumerate(ordered)))
