"""Run a sequence of episodes through a runner and score each one with the environment's check."""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from agent_jit.core import Wrapped
from agent_jit.eval.baselines import Baseline
from agent_jit.eval.metrics import EpisodeResult
from agent_jit.ir import Trace
from agent_jit.tools import ToolCaller, ToolSpec

Runner = Callable[["Episode"], Awaitable[tuple[str, int, str]]]


@dataclass(frozen=True)
class Episode:
    request: str
    tools: ToolCaller
    # Scores the finished episode from the environment's own state and the final answer; the
    # runner cannot influence it.
    check: Callable[[str], bool]


@dataclass(frozen=True)
class Outcome:
    results: list[EpisodeResult]
    stopped: str | None  # why the run ended early (a fatal exception), or None


class SwappableTools:
    """A ToolCaller whose target changes per episode, so one wrapped agent sees fresh worlds."""

    def __init__(self) -> None:
        self._tools: ToolCaller | None = None
        self._check: Callable[[str], bool] = lambda _: False

    def swap(self, tools: ToolCaller, check: Callable[[str], bool]) -> None:
        self._tools, self._check = tools, check

    def _current(self) -> ToolCaller:
        if self._tools is None:
            raise RuntimeError("no episode is active")
        return self._tools

    def specs(self) -> tuple[ToolSpec, ...]:
        return self._tools.specs() if self._tools is not None else ()

    def spec(self, name: str) -> ToolSpec:
        return self._current().spec(name)

    async def call(self, name: str, args: Mapping[str, Any]) -> Any:
        return await self._current().call(name, args)

    def success(self, trace: Trace) -> bool:
        """The ``success_check`` for a wrapped agent: the active episode's own check."""
        return self._check(trace.answer)


def baseline_runner(baseline: Baseline) -> Runner:
    async def run(episode: Episode) -> tuple[str, int, str]:
        return await baseline.run(episode.request, episode.tools)

    return run


class JitRunner:
    def __init__(self, wrapped: Wrapped, swappable: SwappableTools) -> None:
        self._wrapped = wrapped
        self._swappable = swappable

    async def run(self, episode: Episode) -> tuple[str, int, str]:
        self._swappable.swap(episode.tools, episode.check)
        result = await self._wrapped.run(episode.request)
        tokens = result.router_tokens + result.inner_tokens + result.phrasing_tokens
        return result.answer, tokens, "agent" if result.path == "plain" else result.path


async def run_episodes(
    episodes: Iterable[Episode],
    run: Runner,
    compile_tokens: Callable[[], int] = lambda: 0,
    fatal: tuple[type[Exception], ...] = (),
    clock: Callable[[], float] = time.perf_counter,
    llm_tokens: Callable[[], int] | None = None,
) -> Outcome:
    """Run each episode, score it with its own check, and attribute tokens and compile cost.

    ``llm_tokens`` reads the model client's running total; when given, an episode's tokens are the
    change in that total, so a crashed or interrupted episode still carries what it spent. Latency
    stops before the check runs. A ``fatal`` exception ends the run but keeps the interrupted
    episode (path ``"stopped"``) in the results.
    """
    results: list[EpisodeResult] = []
    spent = compile_tokens()
    for episode in episodes:
        llm_before = llm_tokens() if llm_tokens is not None else 0
        started = clock()
        seconds: float | None = None
        stopped: str | None = None
        try:
            answer, tokens, path = await run(episode)
            seconds = clock() - started
            success = bool(episode.check(answer))
        except fatal as exc:
            stopped = f"{type(exc).__name__}: {exc}"
            answer, tokens, path, success = stopped, 0, "stopped", False
        except Exception as exc:  # recorded as a failed episode, never hidden
            answer, tokens, path, success = f"{type(exc).__name__}: {exc}", 0, "error", False
        if seconds is None:
            seconds = clock() - started
        if llm_tokens is not None:
            tokens = llm_tokens() - llm_before
        total = compile_tokens()
        results.append(
            EpisodeResult(episode.request, answer, tokens, total - spent, seconds, path, success)
        )
        spent = total
        if stopped is not None:
            return Outcome(results, stopped)
    return Outcome(results, None)
