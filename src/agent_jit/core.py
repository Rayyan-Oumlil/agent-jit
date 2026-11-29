"""The ``AgentJIT`` facade: wrap an agent, record its runs, compile repeated ones, route to them."""

from __future__ import annotations

import uuid
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from agent_jit.compiler import CompiledSkill, compile_branched, compile_skill, skill_is_current
from agent_jit.ir import OutcomeUnknown, Refusal, Trace, TraceStep
from agent_jit.journal import Journal, JournaledTools
from agent_jit.roi import DEFAULT_ROUTER_TOKENS, worth_compiling
from agent_jit.router import Route, route
from agent_jit.runtime import execute, synthetic_history
from agent_jit.slicer import slice_trace
from agent_jit.stats import CircuitBreaker, RunStats, StatsBook
from agent_jit.store import TraceStore
from agent_jit.tools import Agent, LLMClient, ToolCaller, ToolSpec, schema_hash
from agent_jit.tracer import RecordingLLM, RecordingTools

SuccessCheck = Callable[[Trace], bool]
GroupKey = tuple[str, ...]
SkillKey = tuple[GroupKey, ...]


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
        router_token_estimate: int | None = None,
        breaker: CircuitBreaker | None = None,
    ) -> None:
        self._store = TraceStore(db_path)
        self._journal = Journal(db_path)
        self._min_support = min_support
        self._skills_dir = Path(skills_dir)
        self._router_token_estimate = router_token_estimate
        self._breaker = breaker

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
            self._router_token_estimate,
            self._breaker if self._breaker is not None else CircuitBreaker(),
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
        router_token_estimate: int | None = None,
        breaker: CircuitBreaker | None = None,
    ) -> None:
        self._agent = agent
        self._llm = llm
        self._tools = tools
        self._success_check = success_check
        self._store = store
        self._journal = journal
        self._min_support = min_support
        self._skills_dir = skills_dir
        self._estimate = router_token_estimate
        self._breaker = breaker if breaker is not None else CircuitBreaker()
        self._skills: dict[SkillKey, CompiledSkill] = {}
        self._groups: dict[GroupKey, list[Trace]] = {}
        self._loaded = False
        self._ns = uuid.uuid4().hex[:8]  # keeps a shared breaker's keys apart per wrapped agent
        self._attempted: dict[str, object] = {}
        self._made = 0
        self._router_spent = 0
        self._router_calls = 0
        self._stats = StatsBook()
        self._refusals: list[str] = []
        self._problems: list[str] = []
        self._skipped: dict[SkillKey, str] = {}
        self._disabled: dict[str, str] = {}

    @property
    def refusals(self) -> tuple[str, ...]:
        """Why a repeated pattern was not compiled."""
        return tuple(self._refusals)

    @property
    def problems(self) -> tuple[str, ...]:
        """Bookkeeping that failed after a run had already finished (never raised: the run's
        writes have happened, so the caller must still get its result)."""
        return tuple(self._problems)

    @property
    def stats(self) -> RunStats:
        return self._stats.snapshot()

    @property
    def disabled(self) -> tuple[str, ...]:
        """Skills switched off, with the reason: a tool schema changed or the breaker tripped."""
        return tuple(f"{name}: {why}" for name, why in self._disabled.items())

    @property
    def skipped(self) -> tuple[str, ...]:
        """Groups the ROI gate declined to compile."""
        return tuple(self._skipped.values())

    async def run(self, request: str) -> RunResult:
        offered = self._offered()
        routed, router_tokens = await route(self._llm, request, offered)
        if offered:
            self._router_spent += router_tokens
            self._router_calls += 1
        run_id = uuid.uuid4().hex
        tools = JournaledTools(self._tools, self._journal, run_id)
        if routed is None:
            result = await self._run_plain(request, run_id, tools, router_tokens)
        else:
            result = await self._run_compiled(routed, request, run_id, tools, router_tokens)
            self._breaker.record(self._breaker_key(routed.skill), result.path == "fallback")
        self._stats.add(result)
        return result

    def _breaker_key(self, skill: CompiledSkill) -> str:
        return f"{self._ns}:{skill.name}"

    def _specs_for(self, tools: Iterable[str]) -> list[ToolSpec]:
        """Specs of the named tools, found by ``spec`` as the runtime does (not by ``specs``)."""
        found = []
        for name in dict.fromkeys(tools):
            try:
                found.append(self._tools.spec(name))
            except KeyError:
                continue
        return found

    def _next_name(self) -> str:
        n = self._made + 1
        while (self._skills_dir / f"skill_{n}.py").exists():  # another agent's file
            n += 1
        return f"skill_{n}"

    def _offered(self) -> tuple[CompiledSkill, ...]:
        """Skills the router may pick: current schemas and a breaker that has not tripped."""
        offered = []
        for skill in self._skills.values():
            if not skill_is_current(skill, self._specs_for(skill.tools)):
                self._disabled[skill.name] = "a tool schema changed since it was compiled"
            elif self._breaker.tripped(self._breaker_key(skill)):
                self._disabled[skill.name] = "it fell back too often (circuit breaker)"
            else:
                self._disabled.pop(skill.name, None)
                offered.append(skill)
        return tuple(offered)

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
        phrasing = 0
        if outcome.failure is None:
            if outcome.answer is not None:
                return RunResult(outcome.answer, "compiled", 0, router_tokens, 0, 0)
            reply = await self._llm.complete(synthetic_history(request, outcome.steps), [])
            if not reply.tool_calls:
                return RunResult(reply.content, "compiled", 0, router_tokens, 0, reply.tokens)
            phrasing = reply.tokens  # the model needs more tools than the skill ran: hand over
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
        return RunResult(answer, "fallback", llm.calls, router_tokens, llm.tokens, phrasing)

    def _save(self, trace: Trace) -> bool:
        try:
            self._store.save(trace)
        except TypeError as exc:
            self._problems.append(f"run {trace.run_id}: trace not saved: {exc}")
            return False
        return True

    # ------------------------------------------------------------------ compilation

    def _compile_quietly(self, trace: Trace) -> None:
        """Compile, but never let that break a run whose tools already ran."""
        try:
            self._maybe_compile(trace)
        except Exception as exc:
            self._problems.append(f"run {trace.run_id}: compile step failed: {exc!r}")

    def _router_estimate(self) -> int:
        if self._estimate is not None:
            return self._estimate
        if self._router_calls:
            return round(self._router_spent / self._router_calls)
        return DEFAULT_ROUTER_TOKENS

    def _add_to_groups(self, trace: Trace) -> GroupKey:
        """Keep successful traces grouped in memory; the store is read once, not every run."""
        key = _group_key(trace)
        if not self._loaded:
            self._loaded = True
            for old in self._store.successful():
                if old.run_id != trace.run_id:
                    self._groups.setdefault(_group_key(old), []).append(old)
        self._groups.setdefault(key, []).append(trace)
        return key

    def _maybe_compile(self, trace: Trace) -> None:
        key = self._add_to_groups(trace)
        if not key:
            return
        seen = {tool for g in self._groups.values() for t in g for tool in t.schemas}
        hashes = {s.name: schema_hash(s) for s in self._specs_for(seen)}
        family: dict[GroupKey, list[Trace]] = {}
        for k, group in self._groups.items():
            fresh = [t for t in group if _is_fresh(t, hashes)]
            if k and k[0] == key[0] and len(fresh) >= self._min_support:
                family[k] = fresh
        if not family:
            return
        covered = self._covered(key[0])
        signature = (
            tuple(sorted(hashes.items())),
            tuple(sorted((k, len(v)) for k, v in family.items())),
        )
        if set(family) <= covered or self._attempted.get(key[0]) == signature:
            return
        self._attempted[key[0]] = signature
        if len(family) >= 2 and self._compile_family(family):
            return
        for k, traces in family.items():
            if k in covered:
                continue
            if any(other != k and other[: len(k)] == k for other in family):
                self._refusals.append(f"{' -> '.join(k)}: ambiguous, a strict prefix of another")
                continue
            self._compile_group(k, traces)

    def _covered(self, first_tool: str) -> set[GroupKey]:
        """Groups an up-to-date skill already handles, tripped or not."""
        covered: set[GroupKey] = set()
        for skill_key, skill in self._skills.items():
            # A tripped skill still counts: recompiling the same traces would only re-trip it.
            if skill_key[0][0] == first_tool and skill_is_current(
                skill, self._specs_for(skill.tools)
            ):
                covered.update(skill_key)
        return covered

    def _worth_it(self, keys: SkillKey, traces: Sequence[Trace]) -> bool:
        estimate = self._router_estimate()
        if worth_compiling(traces, estimate):
            self._skipped.pop(keys, None)
            return True
        label = " | ".join(" -> ".join(k) for k in keys)
        self._skipped[keys] = f"{label}: inner-loop tokens do not exceed the router estimate"
        return False

    def _compile_family(self, family: dict[GroupKey, list[Trace]]) -> bool:
        keys = tuple(family)
        groups = list(family.values())
        if not self._worth_it(keys, [t for g in groups for t in g]):
            return True  # declined on cost: do not also compile the members one by one
        name = self._next_name()
        try:
            skill = compile_branched(
                groups, name, self._min_support, self._specs_for(_tools_of(groups))
            )
        except Refusal as exc:
            self._refusals.append(f"{' | '.join(' -> '.join(k) for k in keys)}: {exc}")
            return False
        except Exception as exc:
            self._refusals.append(
                f"{' | '.join(' -> '.join(k) for k in keys)}: unexpected: {exc!r}"
            )
            return False
        self._install(keys, skill)
        return True

    def _compile_group(self, key: GroupKey, traces: list[Trace]) -> None:
        if not self._worth_it((key,), traces):
            return
        name = self._next_name()
        try:
            skill = compile_skill(
                traces, name, self._min_support, self._specs_for(_tools_of([traces]))
            )
        except Refusal as exc:
            self._refusals.append(f"{' -> '.join(key)}: {exc}")
            return
        except Exception as exc:
            self._refusals.append(f"{' -> '.join(key)}: unexpected error while compiling: {exc!r}")
            return
        self._install((key,), skill)

    def _install(self, keys: SkillKey, skill: CompiledSkill) -> None:
        self._made += 1
        first = keys[0][0]
        for old_keys in [k for k in self._skills if k[0][0] == first and set(k) & set(keys)]:
            old = self._skills.pop(old_keys)
            self._disabled.pop(old.name, None)
            (self._skills_dir / f"{old.name}.py").unlink(missing_ok=True)
        self._skills[keys] = skill
        try:
            self._skills_dir.mkdir(parents=True, exist_ok=True)
            (self._skills_dir / f"{skill.name}.py").write_text(skill.source, encoding="utf-8")
        except OSError as exc:
            self._problems.append(f"skill {skill.name} kept in memory but not written: {exc}")


def _tools_of(groups: Sequence[Sequence[Trace]]) -> list[str]:
    return [tool for g in groups for t in g for tool in t.schemas]


def _group_key(trace: Trace) -> GroupKey:
    return tuple(step.tool for step in slice_trace(trace).steps)


def _is_fresh(trace: Trace, hashes: dict[str, str]) -> bool:
    """True when every tool the run used still has the schema it had then."""
    return all(
        step.tool in trace.schemas and trace.schemas[step.tool] == hashes.get(step.tool)
        for step in trace.steps
    )


def _renumbered(
    first: tuple[TraceStep, ...], later: tuple[TraceStep, ...]
) -> tuple[TraceStep, ...]:
    return first + tuple(replace(s, index=len(first) + i) for i, s in enumerate(later))
