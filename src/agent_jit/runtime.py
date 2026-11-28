"""Execute compiled skills and build the synthetic history that lets an agent finish the job."""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NoReturn

from agent_jit.compiler import CompiledSkill, load_skill
from agent_jit.guards import Guard, check
from agent_jit.ir import Message, OutcomeUnknown, ToolCallReq, ToolRejected, TraceStep
from agent_jit.provenance import extract, get_transform
from agent_jit.tools import ToolCaller


class GuardViolation(Exception):
    """A guard failed after its step ran; compiled code runs no further tool."""

    def __init__(self, guard: Guard) -> None:
        super().__init__(f"guard {guard.kind} at {guard.path!r} failed at step {guard.step}")
        self.guard = guard


class ExecFailure(Exception):
    """A value the compiled code needed was missing or could not be transformed."""


@dataclass(frozen=True)
class ExecResult:
    answer: str | None
    steps: tuple[TraceStep, ...]
    failure: str | None


class Context:
    """What compiled skills call into: runs tools, checks guards, reads values."""

    def __init__(self, tools: ToolCaller) -> None:
        self._tools = tools
        self._done: list[TraceStep] = []
        self._rechecked: set[int] = set()

    @property
    def done(self) -> tuple[TraceStep, ...]:
        return tuple(self._done)

    async def call(
        self, index: int, tool: str, args: Mapping[str, Any], guards: Sequence[Guard]
    ) -> Any:
        self._recheck_earlier(index, guards)
        effect = self._tools.spec(tool).effect
        frozen = copy.deepcopy(dict(args))
        try:
            result = await self._tools.call(tool, args)
        except ToolRejected as exc:
            self._done.append(TraceStep(index, tool, frozen, {"error": str(exc)}, effect, False))
            raise
        except OutcomeUnknown:
            raise
        except Exception as exc:
            if effect != "read":
                raise
            # A failed read changed nothing, so the agent can safely take over from here.
            reason = f"{type(exc).__name__}: {exc}"
            self._done.append(TraceStep(index, tool, frozen, {"error": reason}, effect, False))
            raise ExecFailure(f"{tool} failed: {reason}") from exc
        self._done.append(TraceStep(index, tool, frozen, copy.deepcopy(result), effect, True))
        for guard in guards:
            if guard.step == index and not check(guard, result):
                raise GuardViolation(guard)
        return result

    def _recheck_earlier(self, index: int, guards: Sequence[Guard]) -> None:
        """Before a step runs, check its guards that concern steps already done.

        A branch's own invariants on the shared steps must hold before any branch tool runs.
        """
        for guard in guards:
            if guard.step < index and id(guard) not in self._rechecked:
                self._rechecked.add(id(guard))
                if not check(guard, self._done[guard.step].result):
                    raise GuardViolation(guard)

    def fail(self, message: str) -> NoReturn:
        raise ExecFailure(message)

    def get(self, result: Any, path: tuple[str | int, ...], transform: str) -> Any:
        fn = get_transform(transform)
        try:
            return fn(extract(result, path))
        except (LookupError, TypeError, ValueError) as exc:
            raise ExecFailure(f"cannot read {path!r} with {transform}: {exc}") from exc


async def execute(skill: CompiledSkill, params: Mapping[str, Any], tools: ToolCaller) -> ExecResult:
    """Run ``skill``. ``failure`` is set when a guard, value or rejected tool stopped it.

    ``OutcomeUnknown`` and unexpected errors propagate: there is no safe fallback after them.
    """
    expected = sorted(p.name for p in skill.params)
    if sorted(params) != expected:
        raise ValueError(f"parameters {sorted(params)} do not match the skill's {expected}")
    ctx = Context(tools)
    run = load_skill(skill)
    answer: str | None = None
    failure: str | None = None
    try:
        answer = await run(ctx, **params)
    except GuardViolation as exc:
        failure = str(exc)
    except ExecFailure as exc:
        failure = str(exc)
    except ToolRejected as exc:
        last = ctx.done[-1].tool if ctx.done else "tool"
        failure = f"{last} was rejected: {exc}"
    return ExecResult(answer, ctx.done, failure)


def synthetic_history(request: str, steps: Sequence[TraceStep]) -> tuple[Message, ...]:
    """The conversation an agent would have had if it had made ``steps`` itself.

    Every call is paired with its result, so the agent sees the work as already done.
    """
    messages: list[Message] = [Message("user", request)]
    for step in steps:
        call_id = f"jit_{step.index}"
        messages.append(
            Message("assistant", "", tool_calls=(ToolCallReq(call_id, step.tool, step.args),))
        )
        # The text is for the LLM to read, so a result that is not JSON is shown by repr
        # rather than losing the history of a write that already happened.
        messages.append(
            Message("tool", json.dumps(step.result, default=repr), tool_call_id=call_id)
        )
    return tuple(messages)
