"""Run statistics and the circuit breaker that switches off a skill that keeps falling back."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agent_jit.core import RunResult


class CircuitBreaker:
    """Trips a skill once more than ``max_fallback_rate`` of its last ``window`` runs fell back.

    It needs at least ``min_runs`` recorded runs first, and a tripped skill stays tripped.
    """

    def __init__(self, window: int = 10, min_runs: int = 5, max_fallback_rate: float = 0.5) -> None:
        if window < 1 or min_runs < 1:
            raise ValueError("window and min_runs must be at least 1")
        if min_runs > window:
            raise ValueError("min_runs larger than window could never trip")
        if not 0.0 <= max_fallback_rate <= 1.0:
            raise ValueError("max_fallback_rate must be between 0 and 1")
        self._window = window
        self._min_runs = min_runs
        self._max_rate = max_fallback_rate
        self._runs: dict[str, deque[bool]] = {}
        self._tripped: set[str] = set()

    def record(self, skill: str, fell_back: bool) -> None:
        runs = self._runs.setdefault(skill, deque(maxlen=self._window))
        runs.append(fell_back)
        if len(runs) >= self._min_runs and sum(runs) / len(runs) > self._max_rate:
            self._tripped.add(skill)

    def tripped(self, skill: str) -> bool:
        return skill in self._tripped


@dataclass(frozen=True)
class RunStats:
    plain: int
    compiled: int
    fallback: int
    router_tokens: int
    inner_tokens: int
    phrasing_tokens: int
    compile_tokens: int  # always 0: the compiler calls no LLM


class StatsBook:
    def __init__(self) -> None:
        self._counts = {"plain": 0, "compiled": 0, "fallback": 0}
        self._router = 0
        self._inner = 0
        self._phrasing = 0

    def add(self, result: RunResult) -> None:
        self._counts[result.path] += 1
        self._router += result.router_tokens
        self._inner += result.inner_tokens
        self._phrasing += result.phrasing_tokens

    def snapshot(self) -> RunStats:
        return RunStats(
            plain=self._counts["plain"],
            compiled=self._counts["compiled"],
            fallback=self._counts["fallback"],
            router_tokens=self._router,
            inner_tokens=self._inner,
            phrasing_tokens=self._phrasing,
            compile_tokens=0,
        )
