"""The ``AgentJIT`` facade: wrap an agent, record its runs, compile repeated ones, route to them."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from agent_jit.compiler import CompiledSkill, compile_skill
from agent_jit.ir import OutcomeUnknown, Refusal, Trace, TraceStep
from agent_jit.journal import Journal, JournaledTools
from agent_jit.router import Route, route
from agent_jit.runtime import execute, synthetic_history
from agent_jit.slicer import slice_trace
from agent_jit.store import TraceStore
from agent_jit.tools import Agent, LLMClient, ToolCaller, schema_hash
from agent_jit.tracer import RecordingLLM, RecordingTools

SuccessCheck = Callable[[Trace], bool]


@dataclass(frozen=True)
class RunResult:
    answer: str
    path: Literal["plain", "compiled", "fallback"]
    inner_llm_calls: int
    router_tokens: int
    inner_tokens: int
    phrasing_tokens: int


class AgentJIT:
    """Shared configuration: one SQLite file for traces and the write journal."""

    def __init__(
        self,
        db_path: str | Path,
        min_support: int = 2,
        skills_dir: str | Path = ".agent_jit/skills",
    ) -> None:
        self._store = TraceStore(db_path)
        self._journal = Journal(db_path)
        self._min_support = min_support
        self._skills_dir = Path(skills_dir)

    def wrap(
        self,
        agent: Agent,
        llm: LLMClient,
        tools: ToolCaller,
        success_check: SuccessCheck | None = None,
    ) -> Wrapped:
        return Wrapped(
            agent,
            llm,
            tools,
            success_check,
            self._store,
            self._journal,
            self._min_support,
            self._skills_dir,
        )


class Wrapped:
    """An agent whose repeated runs get compiled. Skills live as long as this object."""

    def __init__(
        self,
        agent: Agent,
        llm: LLMClient,
        tools: ToolCaller,
        success_check: SuccessCheck | None,
        store: TraceStore,
        journal: Journal,
        min_support: int,
        skills_dir: Path,
    ) -> None:
        self._agent = agent
        self._llm = llm
        self._tools = tools
        self._success_check = success_check
        self._store = store
        self._journal = journal
        self._min_support = min_support
        self._skills_dir = skills_dir
        self._skills: dict[tuple[str, ...], CompiledSkill] = {}
        self._attempted: dict[tuple[str, ...], int] = {}
        self._refusals: list[str] = []
        self._problems: list[str] = []

    @property
    def refusals(self) -> tuple[str, ...]:
        """Why a repeated pattern was not compiled."""
        return tuple(self._refusals)

    @property
    def problems(self) -> tuple[str, ...]:
        """Bookkeeping that failed after a run had already finished (never raised: the run's
        writes have happened, so the caller must still get its result)."""
        return tuple(self._problems)

    async def run(self, request: str) -> RunResult:
        routed, router_tokens = await route(self._llm, request, tuple(self._skills.values()))
        run_id = uuid.uuid4().hex
        tools = JournaledTools(self._tools, self._journal, run_id)
        if routed is None:
            return await self._run_plain(request, run_id, tools, router_tokens)
        return await self._run_compiled(routed, request, run_id, tools, router_tokens)

    async def _run_plain(
        self, request: str, run_id: str, tools: JournaledTools, router_tokens: int
    ) -> RunResult:
        llm, recorder = RecordingLLM(self._llm), RecordingTools(tools)
        try:
            answer = await self._agent(request, llm, recorder, ())
        except OutcomeUnknown:
            self._save(Trace(run_id, request, recorder.steps, "", llm.tokens, None))
            raise
        schemas = {t: schema_hash(self._tools.spec(t)) for t in {s.tool for s in recorder.steps}}
        trace = Trace(run_id, request, recorder.steps, answer, llm.tokens, None, schemas)
        success = self._success_check(trace) if self._success_check is not None else None
        trace = replace(trace, success=success)
        if self._save(trace) and success:
            self._compile_quietly(trace)
        return RunResult(answer, "plain", llm.calls, router_tokens, llm.tokens, 0)

    async def _run_compiled(
        self, routed: Route, request: str, run_id: str, tools: JournaledTools, router_tokens: int
    ) -> RunResult:
        outcome = await execute(routed.skill, routed.params, tools)
        if outcome.failure is None:
            if outcome.answer is not None:
                return RunResult(outcome.answer, "compiled", 0, router_tokens, 0, 0)
            reply = await self._llm.complete(synthetic_history(request, outcome.steps), [])
            return RunResult(reply.content, "compiled", 0, router_tokens, 0, reply.tokens)
        tools.start_replay()
        llm, recorder = RecordingLLM(self._llm), RecordingTools(tools)
        history = synthetic_history(request, outcome.steps)
        try:
            answer = await self._agent(request, llm, recorder, history)
        except OutcomeUnknown:
            steps = _renumbered(outcome.steps, recorder.steps)
            self._save(Trace(run_id, request, steps, "", llm.tokens, None))
            raise
        steps = _renumbered(outcome.steps, recorder.steps)
        # Saved so nothing is lost, but success stays None: fallback runs are never compiled.
        self._save(Trace(run_id, request, steps, answer, llm.tokens, None))
        return RunResult(answer, "fallback", llm.calls, router_tokens, llm.tokens, 0)

    def _save(self, trace: Trace) -> bool:
        try:
            self._store.save(trace)
        except TypeError as exc:
            self._problems.append(f"run {trace.run_id}: trace not saved: {exc}")
            return False
        return True

    def _compile_quietly(self, trace: Trace) -> None:
        """Compile, but never let that break a run whose tools already ran."""
        try:
            self._maybe_compile(trace)
        except Exception as exc:
            self._problems.append(f"run {trace.run_id}: compile step failed: {exc!r}")

    def _maybe_compile(self, trace: Trace) -> None:
        key = _group_key(trace)
        if not key or key in self._skills:
            return
        group = [t for t in self._store.successful() if _group_key(t) == key]
        if len(group) < self._min_support or self._attempted.get(key) == len(group):
            return
        self._attempted[key] = len(group)
        name = f"skill_{len(self._skills) + 1}"
        try:
            skill = compile_skill(group, name, self._min_support)
        except Refusal as exc:
            self._refusals.append(f"{' -> '.join(key)}: {exc}")
            return
        except Exception as exc:
            self._refusals.append(f"{' -> '.join(key)}: unexpected error while compiling: {exc!r}")
            return
        self._skills[key] = skill
        try:
            self._skills_dir.mkdir(parents=True, exist_ok=True)
            (self._skills_dir / f"{name}.py").write_text(skill.source, encoding="utf-8")
        except OSError as exc:
            self._problems.append(f"skill {name} kept in memory but not written to disk: {exc}")


def _group_key(trace: Trace) -> tuple[str, ...]:
    return tuple(step.tool for step in slice_trace(trace).steps)


def _renumbered(
    first: tuple[TraceStep, ...], later: tuple[TraceStep, ...]
) -> tuple[TraceStep, ...]:
    return first + tuple(replace(s, index=len(first) + i) for i, s in enumerate(later))
