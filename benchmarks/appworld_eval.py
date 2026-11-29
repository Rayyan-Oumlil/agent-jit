"""AppWorld evaluation: plain agent, cache baselines and agent-jit over the same train tasks.

Run inside the AppWorld venv with a local ``agent-jit`` install (``pip install -e .``):

    set APPWORLD_ROOT=...\root  &  set PYTHONUTF8=1
    python benchmarks/appworld_eval.py --llm mock --tasks 3
    python benchmarks/appworld_eval.py --llm haiku --tasks 5 --budget-tokens 600000

``--llm mock`` costs nothing and only proves the plumbing (it never solves a task). ``--llm haiku``
reads ``ANTHROPIC_API_KEY``, uses ``claude-haiku-5-5`` only, and stops when the shared token
budget is used up. Success is AppWorld's own evaluator. Note: agent-jit's success signal while
recording is that same evaluator (an oracle); a deployment would need its own signal.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import pathlib
import tempfile
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict
from typing import Any

from appworld import AppWorld, load_task_ids
from appworld_check1 import ALWAYS, SYSTEM, load_function_docs, pick_apps

from agent_jit.adapters.anthropic import AnthropicLLM, BudgetExceeded, cost_usd
from agent_jit.adapters.appworld import AppWorldTools
from agent_jit.adapters.loop_agent import tool_loop_agent
from agent_jit.core import AgentJIT
from agent_jit.eval.baselines import ExactMatchCache, LoopReplay, PlainBaseline, SemanticCache
from agent_jit.eval.harness import (
    Episode,
    JitRunner,
    SwappableTools,
    baseline_runner,
    run_episodes,
)
from agent_jit.eval.metrics import cumulative_net_tokens, summarize
from agent_jit.ir import Message, Reply, ToolCallReq
from agent_jit.tools import LLMClient, ToolCaller, ToolSpec

MODEL = "claude-haiku-5-5"
MAX_TURNS = 12


class MockLLM:
    """Looks up the profile, then completes the task with a wrong answer. Plumbing only."""

    def __init__(self) -> None:
        self.tokens_used = 0

    async def complete(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> Reply:
        reply = self._reply(messages)
        self.tokens_used += reply.tokens
        return reply

    def _reply(self, messages: Sequence[Message]) -> Reply:
        if messages[0].content.startswith("You route"):
            return Reply(json.dumps({"skill": None, "params": {}}), tokens=5)
        calls = [c.name for m in messages for c in m.tool_calls]
        if "supervisor__show_profile" not in calls:
            return Reply("", (ToolCallReq("m1", "supervisor__show_profile", {}),), tokens=10)
        if "supervisor__complete_task" not in calls:
            args = {"answer": "mock", "status": "success"}
            return Reply("", (ToolCallReq("m2", "supervisor__complete_task", args),), tokens=10)
        return Reply("done", tokens=5)


async def agent(request: str, llm: LLMClient, tools: ToolCaller, history: Sequence[Message]) -> str:
    prompt = f"{SYSTEM}\n\nTask: {request}"
    if not history:
        messages = [Message("user", prompt)]
    else:  # fallback: keep the synthetic history, with the system text on the first message
        first, *rest = history
        messages = [Message(first.role, f"{SYSTEM}\n\nTask: {first.content}"), *rest]
    return await tool_loop_agent(request, llm, tools, messages, max_turns=MAX_TURNS)


def episodes(
    task_ids: Sequence[str], docs: dict[str, list[dict[str, Any]]], tag: str
) -> Iterator[Episode]:
    """One fresh world per task; the world stays open while its episode runs."""
    for task_id in task_ids:
        with AppWorld(
            task_id=task_id, experiment_name=f"eval_{tag}", timeout_seconds=None
        ) as world:
            instruction = world.task.instruction
            apps = (*ALWAYS, *pick_apps(instruction))
            task_docs = [t for app in apps for t in docs.get(app, [])]
            yield Episode(
                instruction,
                AppWorldTools(world, task_docs),
                lambda _answer, world=world: bool(world.evaluate().success),
            )


def _clock() -> Callable[[], float]:
    real = REAL_PERF_COUNTER
    return lambda: real()


def fatal_errors(kind: str) -> tuple[type[Exception], ...]:
    """Errors that end a paid run: the budget, and API failures that repeating will not fix."""
    if kind == "mock":
        return (BudgetExceeded,)
    import anthropic

    return (
        BudgetExceeded,
        anthropic.AuthenticationError,
        anthropic.PermissionDeniedError,
        anthropic.BadRequestError,
        anthropic.RateLimitError,
    )


def make_llm(kind: str, budget_tokens: int | None, budget_usd: float | None) -> Any:
    if kind == "mock":
        return MockLLM()
    if budget_usd is None:
        raise SystemExit("--budget-usd is required with --llm haiku")
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise SystemExit("set ANTHROPIC_API_KEY in the environment (never on the command line)")
    from anthropic import AsyncAnthropic

    return AnthropicLLM(
        AsyncAnthropic(api_key=key),
        MODEL,
        budget_tokens or 10**9,
        budget_usd=budget_usd,
    )


REAL_PERF_COUNTER = (
    time.perf_counter
)  # AppWorld freezes time while a world is open: keep the real clock


async def run_system(
    name: str,
    llm: Any,
    kind: str,
    task_ids: Sequence[str],
    docs: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    if name == "jit":
        work = pathlib.Path(tempfile.mkdtemp(prefix="agentjit_"))
        swap = SwappableTools()
        wrapped = AgentJIT(work / "j.sqlite", 2, work / "skills").wrap(
            agent, llm, swap, swap.success
        )
        runner = JitRunner(wrapped, swap).run
    else:
        plain = PlainBaseline(agent, llm)
        baseline = {
            "plain": plain,
            "exact": ExactMatchCache(plain),
            "semantic": SemanticCache(plain),
            "loop": LoopReplay(plain),
        }[name]
        runner = baseline_runner(baseline)
    outcome = await run_episodes(
        episodes(task_ids, docs, name),
        runner,
        fatal=fatal_errors(kind),
        clock=_clock(),
        llm_tokens=lambda: int(llm.tokens_used),
    )
    usage = dict(getattr(llm, "usage", {}))
    return {
        "system": name,
        "summary": summarize(outcome.results),
        "cumulative_net_tokens": cumulative_net_tokens(outcome.results),
        "stopped": outcome.stopped,
        "llm_tokens_used": int(llm.tokens_used),
        "llm_calls": getattr(llm, "calls", None),
        "usage_by_kind": usage,
        "estimated_usd": cost_usd(usage) if usage else None,
        "episodes": [asdict(r) for r in outcome.results],
    }


def select_tasks(args: argparse.Namespace) -> list[str]:
    """Either every ninth task, or whole scenarios (a scenario's variants share an id prefix)."""
    train = load_task_ids("train")
    if not args.scenarios:
        return train[:: args.stride][: args.tasks]
    by_scenario: dict[str, list[str]] = {}
    for task_id in train:
        by_scenario.setdefault(task_id.rsplit("_", 1)[0], []).append(task_id)
    chosen = list(by_scenario.values())[:: args.scenario_stride][: args.scenarios]
    return [task_id for tasks in chosen for task_id in sorted(tasks)]


async def main_async(
    args: argparse.Namespace, save: Callable[[dict[str, Any]], None]
) -> dict[str, Any]:
    docs = load_function_docs(pathlib.Path(os.environ["APPWORLD_ROOT"]))
    task_ids = select_tasks(args)
    per_usd = args.budget_usd / len(args.systems) if args.budget_usd else None
    meta = {
        "llm": args.llm,
        "tasks": task_ids,
        "budget_usd_total": args.budget_usd,
        "budget_usd_per_system": per_usd,
        "selection": "every 6th train scenario, first N, each with its tasks in order"
        if args.scenarios
        else "every ninth train task",
        "success_signal": "AppWorld evaluator (oracle) for both scoring and agent-jit recording",
    }
    report: dict[str, Any] = {"meta": meta, "runs": []}
    try:
        for name in args.systems:
            llm = make_llm(
                args.llm, None, per_usd
            )  # one budget per system, so order is not a factor
            run = await run_system(name, llm, args.llm, task_ids, docs)
            print(name, run["summary"], run["estimated_usd"], run["stopped"] or "", flush=True)
            report["runs"].append(run)
            save(report)
    except BaseException as exc:  # keep what was already paid for, then fail loudly
        report["crashed"] = f"{type(exc).__name__}: {exc}"
        save(report)
        raise
    return report


def main() -> None:
    default_out = pathlib.Path(__file__).parent / "results" / "appworld_eval.json"
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm", choices=["mock", "haiku"], default="mock")
    parser.add_argument("--tasks", type=int, default=3)
    parser.add_argument("--stride", type=int, default=9)
    parser.add_argument("--budget-usd", type=float, default=None)
    parser.add_argument("--scenarios", type=int, default=0)
    parser.add_argument("--scenario-stride", type=int, default=6)
    parser.add_argument("--systems", nargs="+", default=["plain", "jit"])
    parser.add_argument("--out", default=str(default_out))
    args = parser.parse_args()
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    def save(report: dict[str, Any]) -> None:
        out.write_text(json.dumps(report, indent=1))

    asyncio.run(main_async(args, save))


if __name__ == "__main__":
    main()
